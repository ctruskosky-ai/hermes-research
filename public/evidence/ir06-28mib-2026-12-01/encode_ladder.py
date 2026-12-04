#!/usr/bin/env python3
"""IR-06 hosting — ladder encode harness: can a 28 MiB-class asset be served under
Cloudflare Pages' 25 MiB per-file ceiling at SSIM >= 0.98?

===========================================================================
PRE-REGISTRATION (fixed before the first measured encode; also written into
results.json under "pre_registration" by this script before it encodes anything)
===========================================================================
Question. On the fixed source asset recorded in asset-provenance.json, can
locally installed encoders produce a servable file <= 26,214,400 bytes
(Cloudflare Pages' 25 MiB per-file ceiling) whose SSIM against the
same-resolution reference is >= 0.98? If so, which single deploy rule
(served long side + codec + quality) follows, and does it change the
published Cloudflare heavy-workload row?

Quality reference (no cross-resolution scoring). For each rung W the reference
is the source scaled to long side W by Lanczos (`scale=W:-2:flags=lanczos`) and
stored losslessly as PNG. Every encode at that rung is made FROM that reference
PNG, and SSIM is computed against that same PNG. A 1600 px encode is never
compared with the 7952 px original; that would be a defect.

Metric. ffmpeg `ssim` filter over the full frame, both inputs converted to
rgb24 first so that full-range (mjpeg) and limited-range inputs are compared in
one space and no plane is privileged by a colour-range mismatch. The published
SSIM is the filter's `All` value (arithmetic mean of the R, G and B plane
SSIMs), reported to 4 decimals. This is stricter than a luma-weighted score for
the chroma-subsampled codecs, so it cannot overstate quality.

Floor. SSIM >= 0.98 for every row. One global floor; no per-rung floor.

Ladder (fixed). Long sides 6000 / 4000 / 3000 / 2400 / 1600 px.
  libwebp  quality 80, 90, 95        (-quality, compression_level 6, pix_fmt bgra)
  libjxl   quality 80, 90, 95        realised as Butteraugli -distance 2.0 / 1.0 / 0.5
                                     because ffmpeg's libjxl wrapper exposes
                                     -distance and -effort but no -quality
                                     option; 1.0 is libjxl's default and the
                                     distance its documentation equates with
                                     ~q90. Substitution declared here, before
                                     any encode; the parameter actually passed
                                     is recorded on every row.
  mjpeg    -q:v 2, 4, 6              (ffmpeg's mjpeg quality scale, lower = better)
Every point is measured and published, not just the winner.

Closed set (precedence order).
  ENCODE_BELOW_CEILING  at least one point has bytes <= 26,214,400 AND
                        SSIM >= 0.98 against its rung reference
  QUALITY_TRADED        some point is under the ceiling but no point meets the floor
  STILL_OVERSIZE        no point reaches the ceiling at all
  NOT_RUNNABLE          the source asset cannot be built or the encoders are
                        unavailable (the script records which)

Byte accounting. Ceiling 26,214,400 B is printed with every row as bytes and as
a percentage of the ceiling; the source's 29,360,128 B workload figure is the
reason the question exists.

Gates run before the first measured encode: encoder/filter presence, ffmpeg
path and version, asset hash and dimensions, SSIM harness validation on a known
pair (identical -> 1.0000, degraded -> clearly < 1), and, after the ladder, a
determinism re-run of the judged point.
===========================================================================

Outputs
  results.json            ladder table + gates + verdict + provenance summary
  ladder-progress.jsonl   one line per completed point (resume-friendly)
Encode artefacts live OUTSIDE the site tree, under
  Enterprise/Hermes/Runs/ir06-28mib-2026-12-01/
    asset/source.jpg      the fetched photograph (54,326,024 B)
    refs/ref-<W>.png      lossless Lanczos reference per rung
    enc/<W>-<codec>-<q>.<ext>
so the repository does not carry tens of megabytes of images.

Usage: python3 encode_ladder.py [--json-out PATH]
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

FFMPEG = "/home/charles/.hermes/tools/ffmpeg-9.0.1-linux-x64/bin/ffmpeg"
FFPROBE = "/home/charles/.hermes/tools/ffmpeg-9.0.1-linux-x64/bin/ffprobe"
RUN = pathlib.Path("/home/charles/Obsidian/Enterprise/Hermes/Runs/ir06-28mib-2026-12-01")
SOURCE = RUN / "asset/source.jpg"
REFS = RUN / "refs"
ENC = RUN / "enc"
HERE = pathlib.Path(__file__).resolve().parent

WORKLOAD_ASSET_BYTES = 29_360_128          # the pinned 28 MiB asset
CEILING_BYTES = 26_214_400                 # 25 MiB per file, Cloudflare Pages
FLOOR_SSIM = 0.98
RUNGS = [6000, 4000, 3000, 2400, 1600]
CODECS = {
    "libwebp": {"ext": "webp", "params": [("quality", 80), ("quality", 90), ("quality", 95)]},
    "libjxl": {"ext": "jxl", "params": [("distance", 2.0), ("distance", 1.0), ("distance", 0.5)]},
    "mjpeg": {"ext": "jpg", "params": [("q", 2), ("q", 4), ("q", 6)]},
}

PRE_REGISTRATION = {
    "question": ("On the fixed source asset, can locally installed encoders produce a file <= 26,214,400 B "
                 "whose SSIM against the same-resolution Lanczos reference is >= 0.98, and if so which single "
                 "deploy rule (long side + codec + quality) follows?"),
    "ceiling_bytes": CEILING_BYTES,
    "ceiling_basis": "25 MiB per file, Cloudflare Pages; existing citation #sS1 on hosting.html",
    "workload_asset_bytes": WORKLOAD_ASSET_BYTES,
    "floor_ssim": FLOOR_SSIM,
    "floor_note": "single global floor, no per-rung floor, 4 decimals, ffmpeg ssim filter All value",
    "reference_rule": ("each rung reference = source scaled to long side W with scale=W:-2:flags=lanczos, "
                       "stored lossless as PNG; encodes are made from that PNG and scored against it "
                       "(never against the full-resolution original)"),
    "metric_space": "rgb24 for both inputs; All = arithmetic mean of R, G, B plane SSIM",
    "ladder_rungs_long_side_px": RUNGS,
    "codecs": {
        "libwebp": {"params": {"quality": [80, 90, 95]}, "extra": {"compression_level": 6, "pix_fmt": "bgra"}},
        "libjxl": {"params": {"distance": [2.0, 1.0, 0.5]},
                   "declared_substitution": ("ffmpeg's libjxl wrapper exposes -distance/-effort but no -quality; "
                                             "quality 80/90/95 are realised at Butteraugli distance 2.0/1.0/0.5, "
                                             "1.0 being libjxl's default (~q90)")},
        "mjpeg": {"params": {"q": [2, 4, 6]}, "note": "ffmpeg mjpeg quality scale, lower = better"},
    },
    "verdict_set_precedence": ["ENCODE_BELOW_CEILING", "QUALITY_TRADED", "STILL_OVERSIZE", "NOT_RUNNABLE"],
    "deploy_rule_choice": ("among points with bytes <= ceiling and SSIM >= floor, take the largest long side; "
                           "tie-break on higher SSIM, then fewer bytes"),
    "byte_accounting": "every row publishes bytes, % of ceiling, SSIM to 4 dp and floor met/not met",
}


def run(cmd, check=True, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, check=check, **kw)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(p):
    d = json.loads(run([FFPROBE, "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height,pix_fmt,codec_name",
                        "-of", "json", str(p)]).stdout)
    s = d["streams"][0]
    return {"width": s["width"], "height": s["height"], "pix_fmt": s.get("pix_fmt"),
            "codec": s.get("codec_name"), "bytes": pathlib.Path(p).stat().st_size}


def ssim(ref, test):
    """SSIM of `test` against `ref`, both converted to rgb24, full frame."""
    chain = "[0:v]format=rgb24[a];[1:v]format=rgb24[b];[a][b]ssim"
    r = run([FFMPEG, "-hide_banner", "-nostats", "-i", str(test), "-i", str(ref),
             "-lavfi", chain, "-f", "null", "-"], check=False)
    m = re.search(r"SSIM .*All:([0-9.]+)", r.stderr)
    if not m:
        return None, r.stderr[-800:]
    planes = dict(re.findall(r"\b([YURGB]):([0-9.]+)", r.stderr.split("SSIM ", 1)[1]))
    return float(m.group(1)), planes


def build_ref(W):
    REFS.mkdir(parents=True, exist_ok=True)
    out = REFS / f"ref-{W}.png"
    if not out.exists():
        run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(SOURCE),
             "-vf", f"scale={W}:-2:flags=lanczos", "-frames:v", "1", str(out)])
    return out


def encode(ref, codec, key, value, out):
    if codec == "libwebp":
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(ref),
               "-c:v", "libwebp", "-quality", str(value), "-compression_level", "6",
               "-pix_fmt", "bgra", "-frames:v", "1", str(out)]
        label = f"webp quality {value}"
    elif codec == "libjxl":
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(ref),
               "-c:v", "libjxl", "-distance", f"{value:g}", "-effort", "7",
               "-pix_fmt", "rgb24", "-frames:v", "1", str(out)]
        label = f"jxl distance {value:g}"
    else:
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(ref),
               "-c:v", "mjpeg", "-q:v", str(value), "-pix_fmt", "yuvj420p",
               "-frames:v", "1", str(out)]
        label = f"mjpeg q:v {value}"
    t0 = time.time()
    run(cmd)
    return cmd, label, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", default=str(HERE / "results.json"))
    args = ap.parse_args()

    REFS.mkdir(parents=True, exist_ok=True)
    ENC.mkdir(parents=True, exist_ok=True)
    progress = HERE / "ladder-progress.jsonl"

    results = {
        "task": "t_79f75b9f",
        "generated_utc": run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"]).stdout.strip(),
        "pre_registration": PRE_REGISTRATION,
        "gates": {},
        "asset": {},
        "references": [],
        "ladder": [],
        "determinism": {},
        "verdict": {},
    }

    # ---- gate 0: write the pre-registration before any measured encode ----
    pathlib.Path(args.json_out).write_text(json.dumps(results, indent=1) + "\n")
    print("pre-registration written to", args.json_out)

    # ---- gate 1: encoders and filters ----
    ver = run([FFMPEG, "-version"]).stdout.splitlines()[0]
    enc_list = run([FFMPEG, "-hide_banner", "-encoders"]).stdout
    filt_list = run([FFMPEG, "-hide_banner", "-filters"]).stdout
    have = {c: bool(re.search(rf"\b{c}\b", enc_list)) for c in ("libwebp", "libjxl", "mjpeg")}
    results["gates"]["ffmpeg"] = {"path": FFMPEG, "version": ver,
                                  "sha256": sha256_file(FFMPEG),
                                  "size_bytes": os.path.getsize(FFMPEG)}
    results["gates"]["encoders_present"] = have
    results["gates"]["ssim_filter_present"] = bool(re.search(r"^\s*\S+\s+ssim\s", filt_list, re.M))
    results["gates"]["ssim_filter_line"] = next(
        (l.strip() for l in filt_list.splitlines() if re.search(r"\bssim\b", l) and "ssim360" not in l), "")
    if not all(have.values()) or not results["gates"]["ssim_filter_present"]:
        results["verdict"] = {"code": "NOT_RUNNABLE",
                             "basis": f"missing encoder/filter: encoders={have}, "
                                      f"ssim={results['gates']['ssim_filter_present']}"}
        pathlib.Path(args.json_out).write_text(json.dumps(results, indent=1) + "\n")
        print(json.dumps(results["verdict"]))
        return 0

    # ---- gate 2: asset ----
    if not SOURCE.exists():
        results["verdict"] = {"code": "NOT_RUNNABLE", "basis": f"source asset missing at {SOURCE}; "
                                                              "run fetch_asset.py"}
        pathlib.Path(args.json_out).write_text(json.dumps(results, indent=1) + "\n")
        return 0
    src = probe(SOURCE)
    src["sha256"] = sha256_file(SOURCE)
    src["meets_workload_size"] = src["bytes"] >= WORKLOAD_ASSET_BYTES
    src["workload_max_fraction"] = round(src["bytes"] / WORKLOAD_ASSET_BYTES, 4)
    results["asset"] = src
    prov = json.loads((HERE / "asset-provenance.json").read_text())
    results["asset"].update({
        "direct_url": prov["direct_url"], "file_page_url": prov["file_page_url"],
        "http_status": prov["http_status"], "licence": prov["commons_api"]["licence_short_name"],
        "licence_url": prov["commons_api"]["licence_url"],
        "artist": "Giles Laurent", "attribution_required": prov["commons_api"]["attribution_required"],
        "role": "a real photograph, not a synthetic proxy; no upscaling and no added detail were needed "
                f"because {src['bytes']} B already exceeds the {WORKLOAD_ASSET_BYTES} B workload asset",
    })

    # ---- gate 3: harness validation on a known pair ----
    walk = build_ref(1600)
    ident, _ = ssim(walk, walk)
    deg = ENC / "_harness-degraded.png"
    run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(walk),
         "-vf", "gblur=sigma=3", "-frames:v", "1", str(deg)])
    degraded, _ = ssim(walk, deg)
    results["gates"]["ssim_harness"] = {
        "identical_pair_ssim": round(ident, 4) if ident is not None else None,
        "degraded_pair_ssim": round(degraded, 4) if degraded is not None else None,
        "degraded_filter": "gblur=sigma=3 on the 1600 px reference",
        "validated": bool(ident is not None and abs(ident - 1.0) < 5e-5
                          and degraded is not None and degraded < 0.9),
    }
    if not results["gates"]["ssim_harness"]["validated"]:
        results["verdict"] = {"code": "NOT_RUNNABLE",
                             "basis": f"SSIM harness failed validation: {results['gates']['ssim_harness']}"}
        pathlib.Path(args.json_out).write_text(json.dumps(results, indent=1) + "\n")
        return 0
    deg.unlink()

    # ---- ladder ----
    done = set()
    if progress.exists():
        for line in progress.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    prog_fh = open(progress, "a")

    for W in RUNGS:
        ref = build_ref(W)
        rinfo = probe(ref)
        rinfo.update({"long_side": W, "file": str(ref), "sha256": sha256_file(ref),
                      "sha256_prefix": sha256_file(ref)[:16],
                      "build_command": f"ffmpeg -i {SOURCE.name} -vf scale={W}:-2:flags=lanczos -frames:v 1 {ref.name}"})
        results["references"].append(rinfo)
        print(f"[ref] {W}px -> {rinfo['width']}x{rinfo['height']} {rinfo['bytes']} B")
        for codec, spec in CODECS.items():
            for key, value in spec["params"]:
                pid = f"{W}-{codec}-{key}{str(value).replace('.','p')}"
                out = ENC / f"{pid}.{spec['ext']}"
                if pid in done and out.exists():
                    rec = next(json.loads(l) for l in progress.read_text().splitlines()
                               if l.strip() and json.loads(l)["id"] == pid)
                    results["ladder"].append(rec)
                    continue
                cmd, label, secs = encode(ref, codec, key, value, out)
                if not out.exists():
                    results["ladder"].append({"id": pid, "rung": W, "codec": codec, "label": label,
                                              "error": "encoder produced no file"})
                    continue
                s, planes = ssim(ref, out)
                p = probe(out)
                rec = {
                    "id": pid, "rung": W, "long_side": W, "height": p["height"],
                    "codec": codec, "param": {key: value}, "label": label,
                    "file": str(out), "file_bytes": p["bytes"],
                    "pct_of_ceiling": round(100.0 * p["bytes"] / CEILING_BYTES, 2),
                    "bytes_over_ceiling": p["bytes"] - CEILING_BYTES,
                    "under_ceiling": p["bytes"] <= CEILING_BYTES,
                    "ssim": round(s, 6) if s is not None else None,
                    "ssim_4dp": f"{s:.4f}" if s is not None else None,
                    "ssim_planes": {k: round(float(v), 6) for k, v in planes.items()} if planes else {},
                    "floor_met": bool(s is not None and s >= FLOOR_SSIM),
                    "ref_file": ref.name,
                    "ref_sha256_prefix": rinfo["sha256_prefix"],
                    "out_sha256": sha256_file(out),
                    "encode_command": " ".join(cmd),
                    "seconds": round(secs, 2),
                }
                results["ladder"].append(rec)
                prog_fh.write(json.dumps(rec) + "\n")
                prog_fh.flush()
                print(f"[{pid}] {rec['file_bytes']:>10} B ({rec['pct_of_ceiling']:>5.1f}% of ceiling) "
                      f"SSIM {rec['ssim_4dp']} {'PASS' if rec['floor_met'] else 'below floor'} {secs:.1f}s")
    prog_fh.close()

    scored = [r for r in results["ladder"] if r.get("ssim") is not None]
    passing = [r for r in scored if r["under_ceiling"] and r["floor_met"]]
    under = [r for r in scored if r["under_ceiling"]]

    if passing:
        passing.sort(key=lambda r: (-r["rung"], -(r["ssim"] or 0), r["file_bytes"]))
        best = passing[0]
        code = "ENCODE_BELOW_CEILING"
        basis = (f"{len(passing)} of {len(scored)} points are at or below {CEILING_BYTES} B with SSIM >= "
                 f"{FLOOR_SSIM}. The largest such long side is {best['rung']} px ({best['label']}) at "
                 f"{best['file_bytes']} B, {best['pct_of_ceiling']}% of the ceiling, SSIM {best['ssim_4dp']}.")
        enc_args = best["encode_command"].replace(FFMPEG, "").replace(str(RUN), "<RUN>").strip()
        enc_args = re.sub(r"\s+-y\s+", " ", enc_args)
        enc_args = re.sub(r"^-hide_banner\s+-loglevel\s+error\s*", "", enc_args).strip()
        rule = {"long_side_px": best["rung"], "codec": best["codec"], "label": best["label"],
                "param": best["param"], "file_bytes": best["file_bytes"],
                "pct_of_ceiling": best["pct_of_ceiling"], "ssim": best["ssim_4dp"],
                "height_px": best["height"],
                "command": (f"ffmpeg -i source.jpg -vf scale={best['rung']}:-2:flags=lanczos "
                            f"-frames:v 1 ref-{best['rung']}.png && ffmpeg {enc_args}")}
    elif under:
        best = sorted(under, key=lambda r: (-(r["ssim"] or 0)))[0]
        code, basis, rule = "QUALITY_TRADED", (
            f"{len(under)} of {len(scored)} points are at or below the ceiling but none reaches SSIM "
            f"{FLOOR_SSIM}; the best SSIM under the ceiling is {best['ssim_4dp']} at {best['label']} "
            f"({best['rung']} px, {best['file_bytes']} B)."), None
    else:
        smallest = sorted(scored, key=lambda r: r["file_bytes"])[0]
        code, basis, rule = "STILL_OVERSIZE", (
            f"no point reaches the ceiling; the smallest file measured is {smallest['file_bytes']} B "
            f"({smallest['pct_of_ceiling']}% of the ceiling) at {smallest['label']}."), None

    results["verdict"] = {
        "code": code, "basis": basis, "passing_points": len(passing),
        "points_under_ceiling": len(under), "points_scored": len(scored),
        "deploy_rule": rule,
        "changes_cloudflare_row": bool(code == "ENCODE_BELOW_CEILING"),
    }

    # ---- gate 4: determinism of the judged point ----
    if rule:
        jp = next(r for r in results["ladder"] if r["id"] == f"{rule['long_side_px']}-{rule['codec']}-"
                  f"{list(rule['param'])[0]}{str(list(rule['param'].values())[0]).replace('.', 'p')}")
        ref = REFS / f"ref-{rule['long_side_px']}.png"
        rerun = ENC / ("_det-" + pathlib.Path(jp["file"]).name)
        key, value = list(rule["param"].items())[0]
        encode(ref, rule["codec"], key, value, rerun)
        h1, h2 = sha256_file(jp["file"]), sha256_file(rerun)
        results["determinism"] = {
            "point": jp["id"], "first_sha256": h1, "rerun_sha256": h2,
            "byte_identical": h1 == h2,
            "first_bytes": jp["file_bytes"], "rerun_bytes": rerun.stat().st_size,
            "second_ssim": round(ssim(ref, rerun)[0], 6),
        }
        rerun.unlink()

    pathlib.Path(args.json_out).write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results["verdict"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())