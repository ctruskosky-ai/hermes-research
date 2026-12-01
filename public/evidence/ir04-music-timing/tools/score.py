# Deterministic scorer: candidate MIDI vs hidden ground truth (IR-04 music timing).
# Usage: python score.py <truth_dir> <run_dir> <candidate.mid> <timing.log> <label>
# Matches GT notes (pitch exact, onset within 80 ms of audible OR steady anchor),
# scores glide representation (bend sweep / passing steps / from-note extension),
# reports FP/missed notes, onset/duration errors, and timing-log phase stats.
import json, sys, os, statistics
import mido

def load_gt(truth):
    for p in (f"{truth}/reference-ground-truth.json",):
        os.chmod(p, 0o600)
        gt = json.load(open(p))
        os.chmod(p, 0o000)
        return gt

def parse_midi(path):
    mid = mido.MidiFile(path)
    tpb = mid.ticks_per_beat
    tempo = 500000.0
    for tr in mid.tracks:
        for m in tr:
            if m.type == "set_tempo":
                tempo = m.tempo
                break
        else:
            continue
        break
    spb = tempo / 1e6 / tpb
    notes, bends = [], []  # notes: onset,pitch,dur,ch ; bends: (t,ch,val)
    rpn_range = {}
    rpn_state = {}
    open_notes = {}  # (track_id, ch, pitch) -> FIFO list of pending onsets
    for tr in mid.tracks:
        t = 0.0
        for m in tr:
            if m.time:
                t += m.time * spb
            if m.type == "note_on" and m.velocity:
                open_notes.setdefault((id(tr), m.channel, m.note), []).append((t, m.velocity))
            elif m.type == "note_off" or (m.type == "note_on" and not m.velocity):
                k = (id(tr), m.channel, m.note)
                if open_notes.get(k):
                    on, v = open_notes[k].pop(0)
                    notes.append(dict(onset=on, pitch=m.note, dur=t - on, ch=m.channel, vel=v))
            elif m.type == "pitchwheel":
                bends.append((t, m.channel, m.pitch))
            elif m.type == "control_change" and m.control in (98, 99, 6, 38):
                # track RPN state machine: only record CC6/CC38 when RPN0 is selected
                st = rpn_state.setdefault(m.channel, {})
                if m.control == 99:
                    st["99"] = m.value
                elif m.control == 98:
                    st["98"] = m.value
                elif m.control in (6, 38) and st.get("99") == 0 and st.get("98") == 0:
                    rpn_range.setdefault(m.channel, {99: 0, 98: 0})[m.control] = m.value
    notes.sort(key=lambda n: n["onset"])
    return notes, bends, rpn_range

def bend_semi_span(vals, ch_range):
    # max upward excursion of bend values; assume +-2 semis if range unknown
    rng = 2.0
    r = ch_range or {}
    if r.get(99) == 0 and r.get(98) == 0 and r.get(6):
        rng = float(r.get(6))
    peak = max(vals) if vals else 0
    return peak / 8192.0 * rng

def score(gt, cand_path, log_path, label):
    notes, bends, rpn = parse_midi(cand_path)
    used = set()
    matches, missed = [], []
    for gtn in sorted(gt["notes"], key=lambda n: n["audible_onset"]):
        best, best_err, anchor = None, None, None
        for i, cn in enumerate(notes):
            if i in used:
                continue
            for anc_name, anc in (("audible", gtn["audible_onset"]), ("steady", gtn["steady_onset"])):
                err = cn["onset"] - anc
                if cn["pitch"] == gtn["pitch"] and abs(err) <= 0.08:
                    if best is None or abs(err) < abs(best_err):
                        best, best_err, anchor, bi = cn, err, anc_name, i
        if best is not None:
            used.add(bi)
            matches.append(dict(gt=gtn["id"], pitch=gtn["pitch"], anchor=anchor,
                                onset_err=round(best_err, 4),
                                dur_err=round(best["dur"] - gtn["dur"], 4)))
        else:
            missed.append(dict(gt=gtn["id"], pitch=gtn["pitch"],
                               audible_onset=gtn["audible_onset"]))
    glide_ids = {g["id"] for g in gt["glides"]}
    # classify leftover candidate notes
    fps = []
    glide_ev = {g["id"]: dict(bend=False, steps=[], tie=False) for g in gt["glides"]}
    for i, cn in enumerate(notes):
        if i in used:
            continue
        inside_glide = None
        for g in gt["glides"]:
            if g["start"] - 0.12 <= cn["onset"] <= g["end"] + 0.06 and \
               min(g["from_pitch"], g["to_pitch"]) < cn["pitch"] < max(g["from_pitch"], g["to_pitch"]):
                inside_glide = g["id"]
        if inside_glide is not None:
            glide_ev[inside_glide]["steps"].append(cn["pitch"])
        else:
            # from-pitch extension check: note == from_pitch, onset ~slide start, held to arrival
            for g in gt["glides"]:
                if cn["pitch"] == g["from_pitch"] and abs(cn["onset"] - g["start"]) <= 0.09 \
                   and cn["onset"] + cn["dur"] >= g["end"] - 0.06:
                    glide_ev[g["id"]]["tie"] = True
                    break
            else:
                fps.append(dict(onset=round(cn["onset"], 3), pitch=cn["pitch"],
                                dur=round(cn["dur"], 3)))
    for g in gt["glides"]:
        evs = [(v, ch) for (t, ch, v) in bends if g["start"] - 0.12 <= t <= g["end"] + 0.12]
        if evs:
            span = max(bend_semi_span([v for v, c in evs if c == ch], rpn.get(ch, {}))
                       for ch in {c for _, c in evs})
            if span >= 0.5:
                glide_ev[g["id"]]["bend"] = True
    res = dict(
        label=label,
        candidate_notes=len(notes),
        gt_notes=len(gt["notes"]),
        matched=len(matches),
        recall=round(len(matches) / len(gt["notes"]), 4),
        false_positives=fps,
        missed=missed,
        onset_err_median=round(statistics.median(abs(m["onset_err"]) for m in matches), 4) if matches else None,
        onset_err_max=round(max(abs(m["onset_err"]) for m in matches), 4) if matches else None,
        dur_err_median=round(statistics.median(abs(m["dur_err"]) for m in matches), 4) if matches else None,
        glides={str(g["id"]): glide_ev[g["id"]] for g in gt["glides"]},
        bend_events=len(bends),
        rpn_ranges={str(k): v for k, v in rpn.items()},
    )
    # timing log
    if log_path and os.path.exists(log_path):
        lines = [l.split(" | ") for l in open(log_path).read().strip().splitlines() if " | " in l]
        phases = [l[1].strip() for l in lines if len(l) > 1]
        try:
            from datetime import datetime
            ts = [datetime.fromisoformat(l[0].strip()) for l in lines if "T" in l[0]]
            res["timing"] = dict(start=str(ts[0]) if ts else None,
                                 done=str(ts[-1]) if ts else None,
                                 wall_s=round((ts[-1] - ts[0]).total_seconds(), 1) if len(ts) > 1 else None,
                                 phase_counts={p: phases.count(p) for p in sorted(set(phases))})
        except Exception as e:
            res["timing"] = dict(error=str(e))
    return res, matches

def main():
    truth, run, cand, log, label = sys.argv[1:6]
    gt = load_gt(truth)
    res, matches = score(gt, cand, log, label)
    out = f"{run}/score/{label}.json"
    os.makedirs(f"{run}/score", exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print(f"saved {out}")

if __name__ == "__main__":
    main()
