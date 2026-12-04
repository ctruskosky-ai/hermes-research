#!/usr/bin/env python3
"""IR-02 (card t_97d4fc13): can a GATED coverage re-rank keep t_638b0050's 13/15 recall@10
without the precision loss that coverage-first ranking caused?

OFFLINE SIMULATION, READ-ONLY. Nothing here changes shipped Hermes code; the base pipeline
(sanitizer, FTS5 stages, trigram retry, title route, _discover() view) is imported unchanged
from the t_638b0050 scorer, which re-implemented it from the installed build (caafe5389ae5).
The live store is copied to scratch and opened mode=ro; the FTS5 index used here is rebuilt in
scratch from the in-scope rows only.

================================ PRE-REGISTRATION ================================
Written before the first scored G2 run. The two G2 constants below were fixed from the
ALREADY-PUBLISHED t_638b0050 diagnostics (F2 per-probe coverage values), not from any G2
result; neither is revisited after scoring.

QUESTION. On the same 15 scored probes and the same pinned 2026-11-29 11:16:00 CST corpus,
does a gated coverage re-rank keep recall@10 at >=13/15 with zero regressions while restoring
top-10 mean term coverage to >=0.65 (baseline 0.685) and holding rank-1 hits at >=6 (baseline 6)?

G2 — GATED RE-RANK (the rule being scored).
  The shipped candidate order is (cron tier, stage index, bm25). G2 keeps it. A candidate may
  be moved AHEAD of another only when BOTH hold:
    (a) MARGIN: its best-message coverage exceeds the other's by >= G2_MARGIN; and
    (b) BAND:   its best-message coverage is >= (the pool's maximum coverage - G2_BAND).
  Ordering is a single stable forward-insertion pass: candidates are taken in shipped order and
  each is inserted as far forward as (a)+(b) permit. The pass never crosses a cron-tier
  boundary, so the shipped cron demotion is preserved, and a candidate that fails (b) is never
  promoted at all. Nothing else about the pipeline changes.

  G2_MARGIN = 0.20 and G2_BAND = 0.45, chosen as follows:
  - Coverage is quantised in steps of 1/|terms|; the frozen probes carry 2-10 terms, i.e. steps
    of 0.10-0.50. 0.20 is the smallest round margin that is at least a full term on every probe
    with <=5 terms and at least two terms on the >=9-term probes (Q11, Q12, Q13), so an overtake
    needs a real difference in matched content words rather than one incidental substring.
  - The band is set to the smallest round value that still admits the WEAKEST published F2
    recovery: Q05's target sits at best-message coverage 0.571 against a pool maximum of 1.0, a
    shortfall of 0.429, so 0.45 admits it while the pool maximum bounds everything else. A
    smaller band would mechanically exclude one of the three recoveries the question is about
    and would make the test vacuous; a larger one would let the band stop binding at all.

CLOSED VERDICT SET (exactly one token, judged on G2+retry, the shipping candidate):
  PRECISION_RECOVERED  recall@10 >= 13/15, zero regressions among the baseline's 10 hits,
                       top-10 mean coverage >= 0.65 and rank-1 hits >= 6
  RECALL_TRADED        coverage >= 0.65 but recall@10 < 13/15 or a regression or rank-1 < 6
  NO_GAIN              top-10 mean coverage still < 0.65 (recall may be anything)
  NOT_RUNNABLE         the baseline replay or the published F2 row does not reproduce
G2-alone is reported separately and is not the shipping candidate.

VARIANTS (same probe set, same index): baseline; F2 as published (coverage-first ranking);
F1+F2+F3 as published (the row that carried the 0.577 / 42 cost); G2 alone (gated re-rank, no
retry); G2+retry (the retry fires exactly as in F2, the ranking is gated).

MANDATORY GATES before any G2 number is scored: the baseline replay must reproduce all 13
published criteria, and the F2 / all-fix rows must reproduce the published per-probe ranks and
precision metrics.

NOT SIMULATED / NOT CLAIMED: no Hermes source edited, no live index rebuilt, no semantic layer,
no snippet/hydration cost, no latency measurement.
==================================================================================
"""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_SCRIPT = HERE.parent / "ir02-lexical-fix-2026-12-01" / "score_lexical_fixes.py"

spec = importlib.util.spec_from_file_location("ir02_lexical_base", BASE_SCRIPT)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

# --- scratch workspace of our own (never the live store, never the base run's index) --------
base.WORKDIR = Path(os.environ.get("TMPDIR", "/tmp")) / "ir02-gated-rerank"
base.COPY = base.WORKDIR / "state.db"
base.INDEX = base.WORKDIR / "ir02_index.db"

G2_MARGIN = 0.20
G2_BAND = 0.45
EPS = 1e-9

VARIANTS = [(), ("F2",), ("F1", "F2", "F3"), ("G2",), ("G2", "RETRY")]


def label(fixes):
    if not fixes:
        return "baseline"
    return "+".join(fixes)


# --------------------------------------------------------------------------------- rank views
def gate_order(ordered, max_cov):
    """Single stable forward-insertion pass under the G2 rule (see docstring)."""
    out = list(ordered)
    start = 0
    while start < len(out):
        end = start
        tier_src = out[start]["cron"]
        while end < len(out) and out[end]["cron"] == tier_src:
            end += 1
        block = out[start:end]
        res = []
        for c in block:
            eligible = c["cov"] >= max_cov - G2_BAND - EPS
            pos = len(res)
            if eligible:
                while pos > 0 and (res[pos - 1]["cov"] <= c["cov"] - G2_MARGIN + EPS):
                    pos -= 1
            res.insert(pos, c)
        out[start:end] = res
        start = end
    return out


def live_view(store, pool, fixes, limit=base.LIMIT):
    """_discover() shape: cron tier, [F3 tier], [coverage | gated], stage, bm25; lineage
    dedupe; limit."""
    def key(c):
        return (
            1 if store.source_of(c["sid"]) in ("cron",) else 0,
            1 if ("F3" in fixes and c["boil"] >= base.BOIL_RATIO) else 0,
            -c["cov"] if "F2" in fixes else 0,
            c["stage"],
            c["bm25"],
        )

    ordered = []
    for c in sorted(pool.values(), key=key):
        d = dict(c)
        d["cron"] = 1 if store.source_of(c["sid"]) in ("cron",) else 0
        ordered.append(d)

    if "F3" in fixes:  # collapse exact duplicate content across candidate sessions
        best = {}
        for c in ordered:
            other = best.get(c["content_hash"])
            if other is None or c["cov"] > other["cov"]:
                best[c["content_hash"]] = c
        ordered = sorted(best.values(), key=key)

    if "G2" in fixes and "F2" not in fixes:
        max_cov = max((c["cov"] for c in pool.values()), default=0.0)
        ordered = gate_order(ordered, max_cov)

    seen, out = set(), []
    for c in ordered:
        root = store.lineage(c["sid"])
        if root in seen:
            continue
        seen.add(root)
        out.append(c)
        if limit is not None and len(out) >= limit:
            break
    return out


def run_query(store, probe, fixes, df):
    """Same pipeline as the base scorer; the only change is that the trigram retry can fire
    without switching the ranking to coverage-first (token RETRY), and G2 re-orders instead."""
    raw = probe["query"]
    san = base.sanitize(raw)
    if "F1" in fixes:
        san = base.fix1_normalize_operators(san)
    terms = base.query_terms(san)
    retry_on = ("F2" in fixes) or ("RETRY" in fixes)
    pool, stages = {}, []

    primary = store.match("messages_fts", san)
    if isinstance(primary, dict):
        stages.append(("fts5_syntax_error", primary))
        primary = []
    pool = base.collect(store, primary, terms, 0, df)
    stages.append(("fts5_unicode61_and", len(primary)))
    stage_name = "fts5_unicode61_and" if primary else None

    if not retry_on:
        if not pool and base.trigram_eligible(san):
            tri = store.match("messages_fts_trigram", base.quote_fts_tokens(san.strip('"').strip()))
            if isinstance(tri, list) and tri:
                pool = base.collect(store, tri, terms, 1, df)
                stages.append(("trigram_substring", len(tri)))
                stage_name = "trigram_substring"
            else:
                stages.append(("trigram_substring", 0))
        if not pool:
            rel = base.or_relaxed(san)
            if rel:
                rs = store.match("messages_fts", rel)
                if isinstance(rs, list) and rs:
                    pool = base.collect(store, rs, terms, 2, df)
                    stages.append(("or_relaxed_unicode61", len(rs)))
                    stage_name = "or_relaxed_unicode61"
                else:
                    stages.append(("or_relaxed_unicode61", 0))

    if retry_on:
        set_cov = max((c["cov"] for c in pool.values()), default=0.0)
        if set_cov < 1.0 or len(pool) < base.LIMIT:
            added, per_term = {}, {}
            for term in terms:
                if len(term) < 3:
                    per_term[term] = "ineligible(<3chars)"
                    continue
                rows = store.match("messages_fts_trigram", f'"{term}"')
                per_term[term] = len(rows) if isinstance(rows, list) else 0
                if isinstance(rows, list) and rows:
                    base.merge(added, base.collect(store, rows, terms, 1, df))
            base.merge(pool, added)
            stages.append(("coverage_gated_trigram_retry",
                           {"set_coverage": round(set_cov, 3), "per_term": per_term,
                            "added": len(added)}))
            if pool and stage_name is None:
                stage_name = "coverage_gated_trigram_retry"
            if not pool:
                rel = base.or_relaxed(san)
                if rel:
                    rs = store.match("messages_fts", rel)
                    if isinstance(rs, list) and rs:
                        base.merge(pool, base.collect(store, rs, terms, 2, df))
                        stages.append(("or_relaxed_unicode61", len(rs)))
                        stage_name = "or_relaxed_unicode61"
        else:
            stages.append(("coverage_gated_trigram_retry", "not_triggered(full coverage)"))

    view = live_view(store, pool, fixes)
    tid = probe.get("target") or ""
    rank = next((i for i, c in enumerate(view, 1) if c["sid"] == tid), None)
    if rank is None and tid:
        if base.title_route(store, raw) == tid:
            rank, stage_name = 1, "session_title_route"
    full = live_view(store, pool, fixes, limit=None)
    pool_rank = next((i for i, c in enumerate(full, 1) if c["sid"] == tid), None)
    tgt = pool.get(tid) if tid else None
    covs = [c["cov"] for c in view]
    return {
        "id": probe["id"], "type": probe["type"], "sanitized": san,
        "terms": terms, "stages": stages, "stage": stage_name or "no_match",
        "n_candidates": len(pool), "target_rank": rank,
        "hit": (None if not tid else rank is not None),
        "target_pool_rank": pool_rank, "target_in_pool": tgt is not None,
        "target_cov": round(tgt["cov"], 3) if tgt else None,
        "target_matched_terms": tgt["matched_terms"] if tgt else [],
        "pool_max_cov": round(max((c["cov"] for c in pool.values()), default=0.0), 3) if pool else None,
        "top10_mean_cov": round(sum(covs) / len(covs), 3) if covs else None,
        "top10_weak": sum(1 for v in covs if v < 0.5),
        "top10_mean_boil": round(sum(c["boil"] for c in view) / len(view), 3) if view else None,
        "top10": [{"sid": c["sid"], "cov": round(c["cov"], 3), "boil": round(c["boil"], 3),
                   "stage": c["stage"], "source": store.source_of(c["sid"])} for c in view],
    }


def main() -> int:
    started = time.time()
    probes = json.loads(base.QUERIES_JSON.read_text())["queries"]
    published = json.loads(base.PUBLISHED_RESULTS.read_text())
    published_by_id = {r["id"]: r for r in published["results"]}
    replay_by_id = {r["id"]: r for r in json.loads(base.PUBLISHED_REPLAY.read_text())}

    idx = base.build_index(force=True)
    store = base.Store(base.sqlite3.connect(f"file:{idx}?mode=ro", uri=True))
    store.conn.row_factory = base.sqlite3.Row
    df = base.build_line_df(store)
    df_time = time.time() - started

    real_targets = {p["id"] for p in probes
                    if p.get("target") and p["target"] in store.sessions}
    scored = [p for p in probes if p["id"] in real_targets]

    per_variant = {}
    for fixes in VARIANTS:
        per_variant[label(fixes)] = {}
        for p in probes:
            probe = dict(p)
            if p["id"] not in real_targets:
                probe["target"] = None
            per_variant[label(fixes)][p["id"]] = run_query(store, probe, set(fixes), df)

    def precision(v):
        vals = [per_variant[v][p["id"]]["top10_mean_cov"] or 0 for p in scored]
        return {
            "pool_mean": round(sum(per_variant[v][p["id"]]["n_candidates"] for p in scored) / len(scored), 1),
            "top10_mean_cov": round(sum(vals) / len(scored), 3),
            "top10_weak_total": sum(per_variant[v][p["id"]]["top10_weak"] for p in scored),
            "top10_mean_boil": round(sum(per_variant[v][p["id"]]["top10_mean_boil"] or 0 for p in scored) / len(scored), 3),
        }

    prec = {label(v): precision(label(v)) for v in VARIANTS}

    # where the top-10 coverage actually goes: how many list entries come from the retry stage
    def stage_mix(v):
        n = weak = 0
        per_stage = {0: [0, 0.0], 1: [0, 0.0], 2: [0, 0.0]}
        for p in scored:
            for e in per_variant[v][p["id"]]["top10"]:
                n += 1
                st = min(e["stage"], 2)
                per_stage[st][0] += 1
                per_stage[st][1] += e["cov"]
                if e["cov"] < 0.5:
                    weak += 1
        return {"top10_entries": n, "weak_entries": weak,
                "by_stage": {f"stage{k}": {"entries": c,
                                           "mean_cov": round(s / c, 3) if c else None}
                             for k, (c, s) in per_stage.items()}}

    base_hits = [p["id"] for p in scored if per_variant["baseline"][p["id"]]["hit"]]
    scores = {}
    for v in VARIANTS:
        res = per_variant[label(v)]
        h = [p["id"] for p in scored if res[p["id"]]["hit"]]
        cls = {}
        for p in scored:
            cls.setdefault(p["type"], [0, 0])
            cls[p["type"]][1] += 1
            if res[p["id"]]["hit"]:
                cls[p["type"]][0] += 1
        scores[label(v)] = {
            "hits": h, "n_hits": len(h),
            "rank1": [p["id"] for p in scored if res[p["id"]]["target_rank"] == 1],
            "n_rank1": sum(1 for p in scored if res[p["id"]]["target_rank"] == 1),
            "regressions": [i for i in base_hits if i not in h],
            "recovered": [i for i in h if i not in base_hits],
            "by_class": cls,
        }

    # ------------------------------------------------------------- gate 1: baseline replay
    b = per_variant["baseline"]
    rank1 = [p["id"] for p in scored if b[p["id"]]["target_rank"] == 1]
    by_class = {}
    for p in scored:
        by_class.setdefault(p["type"], [0, 0])
        by_class[p["type"]][1] += 1
        if b[p["id"]]["hit"]:
            by_class[p["type"]][0] += 1
    stage_counts = base.Counter(b[i]["stage"] for i in base_hits)
    checks = {
        "scored_queries": (len(scored), 15),
        "hits_at_10": (len(base_hits), 10),
        "rank_1": (len(rank1), 6),
        "strict_and_successes": (stage_counts.get("fts5_unicode61_and", 0), 2),
        "or_relaxed_successes": (stage_counts.get("or_relaxed_unicode61", 0), 7),
        "title_route_successes": (stage_counts.get("session_title_route", 0), 1),
        "exact_keyword": (tuple(by_class.get("exact_keyword", [0, 0])), (2, 2)),
        "identifier_edge": (tuple(by_class.get("identifier_edge", [0, 0])), (1, 1)),
        "title_route": (tuple(by_class.get("title_route", [0, 0])), (1, 1)),
        "relaxed_retry": (tuple(by_class.get("relaxed_retry", [0, 0])), (1, 1)),
        "paraphrase": (tuple(by_class.get("paraphrase", [0, 0])), (2, 4)),
        "vocab_mismatch": (tuple(by_class.get("vocab_mismatch", [0, 0])), (2, 4)),
        "multi_session": (tuple(by_class.get("multi_session", [0, 0])), (1, 2)),
    }
    diffs = {k: {"replayed": list(v[0]) if isinstance(v[0], tuple) else v[0],
                 "published": list(v[1]) if isinstance(v[1], tuple) else v[1]}
             for k, v in checks.items() if v[0] != v[1]}
    rank_deltas = {}
    for p in scored:
        mine, live = b[p["id"]]["target_rank"], published_by_id[p["id"]].get("live_rank")
        if mine != live:
            rank_deltas[p["id"]] = {"replayed": mine, "published_live": live,
                                    "published_replay": replay_by_id[p["id"]].get("target_rank_replay")}
    gate1_ok = not diffs

    # ------------------------------------------------- gate 2: published F2 / all-fix rows
    f2 = per_variant["F2"]
    allv = per_variant["F1+F2+F3"]
    pub_f2 = {r["id"]: r for r in published["results"]}
    f2_checks = {
        "f2_hits": (scores["F2"]["n_hits"], 13),
        "f2_hit_set": (scores["F2"]["hits"], ["Q01", "Q02", "Q03", "Q04", "Q05", "Q08", "Q09",
                                              "Q10", "Q11", "Q12", "Q13", "Q14", "Q16"]),
        "f2_rank_Q04": (f2["Q04"]["target_rank"], 2),
        "f2_rank_Q05": (f2["Q05"]["target_rank"], 5),
        "f2_rank_Q12": (f2["Q12"]["target_rank"], 1),
        "f2_precision_mean_cov": (prec["F2"]["top10_mean_cov"], 0.578),
        "f2_precision_weak": (prec["F2"]["top10_weak_total"], 41),
        "allfix_hits": (scores["F1+F2+F3"]["n_hits"], 13),
        "allfix_precision_mean_cov": (prec["F1+F2+F3"]["top10_mean_cov"], 0.577),
        "allfix_precision_weak": (prec["F1+F2+F3"]["top10_weak_total"], 42),
        "allfix_rank_Q04": (allv["Q04"]["target_rank"], 2),
        "allfix_rank_Q05": (allv["Q05"]["target_rank"], 5),
        "allfix_rank_Q12": (allv["Q12"]["target_rank"], 1),
    }
    f2_diffs = {k: {"replayed": list(v[0]) if isinstance(v[0], tuple) else v[0],
                    "published": list(v[1]) if isinstance(v[1], tuple) else v[1]}
                for k, v in f2_checks.items() if v[0] != v[1]}
    gate2_ok = not f2_diffs

    src = dict(store.conn.execute("SELECT source, COUNT(*) FROM sessions GROUP BY source").fetchall())
    total = sum(src.values())
    msg_counts = {
        "messages": store.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0],
        "fts_rows": store.conn.execute("SELECT COUNT(*) FROM messages_fts_docsize").fetchone()[0],
        "trigram_rows": store.conn.execute("SELECT COUNT(*) FROM messages_fts_trigram_docsize").fetchone()[0],
    }

    lines = ["IR-02 gated re-rank (card t_97d4fc13) — read-only replay transcript",
             f"corpus scope: sessions.started_at < {base.BEFORE_TS} (2026-11-29 11:16:00 CST)",
             f"sessions in scope: {total}  by source: {json.dumps(src, sort_keys=True)}",
             f"scratch FTS rebuilt from in-scope rows; line index {len(df)} entries, {df_time:.1f}s",
             f"G2 constants: MARGIN={G2_MARGIN}  BAND={G2_BAND}  (fixed pre-run, see docstring)",
             "", f"GATE 1 — baseline vs published t_78aa89e1 row",
             f"{'check':26s} {'replayed':>10s} {'published':>10s}  ok"]
    for k, (got, want) in checks.items():
        g = "/".join(str(x) for x in got) if isinstance(got, tuple) else str(got)
        w = "/".join(str(x) for x in want) if isinstance(want, tuple) else str(want)
        lines.append(f"{k:26s} {g:>10s} {w:>10s}  {'ok' if got == want else 'DIFF'}")
    lines += ["", f"{'probe':6s} {'class':18s} {'stage':24s} {'rank':>5s} {'pub_live':>8s} {'pub_replay':>10s}"]
    for p in probes:
        r = b[p["id"]]
        lines.append(f"{p['id']:6s} {p['type']:18s} {r['stage']:24s} {str(r['target_rank']):>5s} "
                     f"{str(published_by_id[p['id']].get('live_rank')):>8s} "
                     f"{str(replay_by_id[p['id']].get('target_rank_replay')):>10s}")
    lines += ["", f"rank deltas vs published live ranks: {json.dumps(rank_deltas, sort_keys=True)}",
              "  (Q08 replays at 4 where live showed 3: the live tool also drops hits from the",
              "   calling session's own lineage, and the benchmark artifacts do not record which",
              "   session hosted the run, so that self-skip cannot be reconstructed. Both are hits.)",
              f"GATE 1: {'PASS' if gate1_ok else 'FAIL'}", "",
              "GATE 2 — published F2 and all-fix rows",
              f"{'check':30s} {'replayed':>22s} {'published':>22s}  ok"]
    for k, (got, want) in f2_checks.items():
        g = json.dumps(got) if isinstance(got, (list, tuple)) else str(got)
        w = json.dumps(want) if isinstance(want, (list, tuple)) else str(want)
        lines.append(f"{k:30s} {g:>22s} {w:>22s}  {'ok' if got == want else 'DIFF'}")
    lines += ["", "  note: the card quotes 'top-10 mean 0.577, 42 entries below half coverage' for the",
              "  F2 row. In the published results that figure is the F1+F2+F3 / F2+F3 row; F2 alone",
              "  is 0.578 / 41. Both are reproduced here against the published results.json.",
              f"GATE 2: {'PASS' if gate2_ok else 'FAIL'}", ""]

    ok = gate1_ok and gate2_ok
    if ok:
        lines += ["VARIANT TABLE (15 scored probes)", "",
                  f"{'variant':14s} {'recall':>7s} {'rank1':>6s} {'regr':>5s} {'mean_cov':>9s} {'weak':>5s} {'pool':>6s}"]
        for v in VARIANTS:
            s, pr = scores[label(v)], prec[label(v)]
            lines.append(f"{label(v):14s} {s['n_hits']:>4d}/15 {s['n_rank1']:>6d} "
                         f"{len(s['regressions']):>5d} {pr['top10_mean_cov']:>9.3f} "
                         f"{pr['top10_weak_total']:>5d} {pr['pool_mean']:>6.1f}")
        lines.append("")
        lines.append(f"{'probe':6s} {'baseline':>9s} {'F2':>4s} {'G2':>4s} {'G2+retry':>9s} "
                     f"{'cov base':>9s} {'cov G2R':>8s}")
        for p in scored:
            def r(v, pid):
                x = per_variant[v][pid]["target_rank"]
                return "hit" if x else "-"
            lines.append(f"{p['id']:6s} {str(b[p['id']]['target_rank']):>9s} {str(f2[p['id']]['target_rank']):>4s} "
                         f"{str(per_variant['G2'][p['id']]['target_rank']):>4s} "
                         f"{str(per_variant['G2+RETRY'][p['id']]['target_rank']):>9s} "
                         f"{str(b[p['id']]['top10_mean_cov']):>9s} "
                         f"{str(per_variant['G2+RETRY'][p['id']]['top10_mean_cov']):>8s}")
        lines.append("")
        lines += ["stage mix of the 15 top-10 lists (stage0 = primary AND/OR of the shipped pass, "
                  "stage1 = trigram, stage2 = OR-relaxed)", "",
                  f"{'variant':14s} {'entries':>8s} {'below 0.5':>10s} "
                  f"{'s0 n':>5s} {'s0 cov':>7s} {'s1 n':>5s} {'s1 cov':>7s} {'s2 n':>5s} {'s2 cov':>7s}"]
        for v in VARIANTS:
            sm = stage_mix(label(v))
            bs = sm["by_stage"]
            lines.append(f"{label(v):14s} {sm['top10_entries']:>8d} {sm['weak_entries']:>10d} "
                         f"{bs['stage0']['entries']:>5d} {str(bs['stage0']['mean_cov']):>7s} "
                         f"{bs['stage1']['entries']:>5d} {str(bs['stage1']['mean_cov']):>7s} "
                         f"{bs['stage2']['entries']:>5d} {str(bs['stage2']['mean_cov']):>7s}")
        lines.append("")

    g2r = scores["G2+RETRY"]
    g2r_prec = prec["G2+RETRY"]
    if not ok:
        verdict = "NOT_RUNNABLE"
    elif (g2r["n_hits"] >= 13 and not g2r["regressions"]
          and g2r_prec["top10_mean_cov"] >= 0.65 and g2r["n_rank1"] >= 6):
        verdict = "PRECISION_RECOVERED"
    elif g2r_prec["top10_mean_cov"] >= 0.65:
        verdict = "RECALL_TRADED"
    else:
        verdict = "NO_GAIN"

    lines += [f"VERDICT (G2+retry): {verdict}",
              f"  recall {g2r['n_hits']}/15  regressions {len(g2r['regressions'])}  "
              f"rank1 {g2r['n_rank1']}  mean_cov {g2r_prec['top10_mean_cov']}  "
              f"weak {g2r_prec['top10_weak_total']}",
              f"elapsed {time.time() - started:.1f}s"]

    transcript = "\n".join(lines) + "\n"
    (HERE / "baseline-replay-output.txt").write_text(transcript)
    print(transcript)

    out = {
        "task": "t_97d4fc13",
        "date": "2026-12-01",
        "instrument": ("offline read-only simulation: base pipeline (sanitizer, FTS5 stages, trigram "
                       "retry, title route, _discover view) imported unchanged from "
                       "ir02-lexical-fix-2026-12-01/score_lexical_fixes.py, itself replicated from "
                       "installed build caafe5389ae5; scratch FTS5 index rebuilt from a read-only copy "
                       "of ~/.hermes/state.db; no Hermes source edited, no live index rebuilt"),
        "preregistration": {
            "rule": ("G2: keep the shipped order (cron tier, stage, bm25); move a candidate ahead of "
                     "another only when its best-message coverage exceeds the other's by >= G2_MARGIN "
                     "AND its coverage >= pool maximum coverage - G2_BAND; one stable forward-insertion "
                     "pass, never across a cron-tier boundary"),
            "G2_MARGIN": G2_MARGIN, "G2_BAND": G2_BAND,
            "chosen_from": "published t_638b0050 F2 diagnostics only; not revisited after scoring",
            "margin_why": ("coverage is quantised in steps of 1/|terms| (0.10-0.50 on this probe set); "
                           "0.20 is at least a full term on every probe with <=5 terms and at least two "
                           "terms on the 9-10 term probes, so an overtake needs a real difference in "
                           "matched content words"),
            "band_why": ("smallest round band that still admits the weakest published F2 recovery: Q05's "
                         "target at best-message coverage 0.571 against pool maximum 1.0 (shortfall 0.429); "
                         "smaller would mechanically exclude one of the three recoveries"),
            "verdict_set": ["PRECISION_RECOVERED", "RECALL_TRADED", "NO_GAIN", "NOT_RUNNABLE"],
            "floors": {"recall_at_10": 13, "regressions": 0, "top10_mean_cov": 0.65, "rank1": 6},
            "judged_on": "G2+RETRY",
        },
        "corpus": {"before_ts": base.BEFORE_TS, "before_ts_local": "2026-11-29 11:16:00 CST",
                   "sessions_in_scope": total, "by_source": src,
                   "hidden_sources": list(base.HIDDEN), "trigram_excluded": list(base.TRI_EXCLUDED),
                   "index_rows": msg_counts, "line_df_entries": len(df)},
        "gates": {
            "baseline_gate": {"checks": {k: {"replayed": checks[k][0], "published": checks[k][1],
                                             "ok": checks[k][0] == checks[k][1]} for k in checks},
                              "passed": gate1_ok, "rank_deltas": rank_deltas},
            "published_row_gate": {"checks": {k: {"replayed": f2_checks[k][0],
                                                  "published": f2_checks[k][1],
                                                  "ok": f2_checks[k][0] == f2_checks[k][1]}
                                              for k in f2_checks},
                                   "passed": gate2_ok,
                                   "note": ("the 0.577 / 42 cost in the card is the F1+F2+F3 row of the "
                                            "published results; F2 alone is 0.578 / 41. Both reproduced.")},
            "all_passed": ok,
        },
        "verdict": verdict,
        "verdict_basis": {
            "variant": "G2+RETRY",
            "recall_at_10": g2r["n_hits"], "rank1": g2r["n_rank1"],
            "regressions": g2r["regressions"],
            "top10_mean_cov": g2r_prec["top10_mean_cov"],
            "top10_weak_total": g2r_prec["top10_weak_total"],
            "floors_met": {"recall": g2r["n_hits"] >= 13, "no_regressions": not g2r["regressions"],
                           "mean_cov": g2r_prec["top10_mean_cov"] >= 0.65,
                           "rank1": g2r["n_rank1"] >= 6},
        },
        "variants": {label(v): dict(scores[label(v)], **prec[label(v)], **stage_mix(label(v)))
                     for v in VARIANTS},
        "per_probe": {p["id"]: {
            "type": p["type"], "query": p["query"], "target": p.get("target"),
            "scored": p["id"] in real_targets,
            "ranks": {label(v): per_variant[label(v)][p["id"]]["target_rank"] for v in VARIANTS},
            "coverage": {label(v): {"mean": per_variant[label(v)][p["id"]]["top10_mean_cov"],
                                    "weak": per_variant[label(v)][p["id"]]["top10_weak"],
                                    "pool": per_variant[label(v)][p["id"]]["n_candidates"],
                                    "pool_max": per_variant[label(v)][p["id"]]["pool_max_cov"],
                                    "target_cov": per_variant[label(v)][p["id"]]["target_cov"],
                                    "target_pool_rank": per_variant[label(v)][p["id"]]["target_pool_rank"]}
                         for v in VARIANTS},
            "top10": {label(v): per_variant[label(v)][p["id"]]["top10"] for v in ((), ("F2",), ("G2",), ("G2", "RETRY"))},
            "stages": {label(v): per_variant[label(v)][p["id"]]["stages"] for v in VARIANTS},
        } for p in probes},
        "limits": [
            "offline simulation of a ranking rule; nothing is patched into Hermes",
            "15 hand-written probes, one machine, one build; +/-1 rank noise as before",
            "top-10 mean coverage counts every entry in the list, so a probe whose pool holds 1-3 "
            "candidates scores 1.0 for free; the retry that buys the recall necessarily fills those "
            "lists, which is part of the measured cost and is not removed by any ordering rule",
            "coverage counts function words (which/actually) as heavily as content words",
        ],
    }
    (HERE / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())