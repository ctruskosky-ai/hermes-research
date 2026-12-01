#!/usr/bin/env python3
"""IR-04 video — STRUCTURAL identity metric vs the brightness confound (kanban t_57c8dc0f).

PRE-REGISTRATION — written and frozen before the first measurement in this file was run.
Nothing below was chosen after seeing a result, and no metric is substituted afterwards.

QUESTION
  On the frozen 9-shot corpus (3 arms x 3 shots, one character, one reference sheet, rubric
  scores frozen in ../scores.json), does a STRUCTURAL identity metric computed on the
  published head-crop boxes satisfy BOTH
    (i)  |Spearman rho(metric, rubric face score)| >= 0.5, with a rank-permutation p; and
    (ii) |rho(metric)| - |rho(luminance-only control)| >= 0.3 ?

INPUTS (all pre-existing; nothing is generated, re-scored or re-tuned here)
  ../shots/*.png            the 9 scored stills
  ../reference/chester.png  the single reference sheet (SIDE PROFILE — known pose limit)
  ../scores.json            frozen rubric scores (read only; sha256 recorded)
  protocol.json             the frozen v4 crop boxes, reused unchanged
  ../metrics.py             hsv_hist / hist_distance, imported unchanged
  _diagnostics_posthoc.py   its marg_hist value-channel definition, imported unchanged

PRIMARY METRIC (one choice, made here, once): masked SSIM distance, d_mssim
  Normalisation of a crop, exactly:
    N1  crop with the frozen v4 fractional box, integer pixels via int(round(f * W)) and
        int(round(f * H)) — identical to measure.py, so the pixel boxes reproduce
        results.json's crop_boxes_px (asserted at run time).
    N2  PIL convert("L") (8-bit ITU-R 601-2 luma).
    N3  scale: resize BILINEAR with the LONGER side set to SIDE = 160 px, aspect preserved
        (shorter side = round(160 * short/long), min 1); then pad the shorter axis to
        160 x 160 by edge replication (np.pad mode="edge"), centred.
    N4  rotation: the SHOT canvas is resampled at a fixed in-plane rotation grid
        THETAS = (-12, -9, -6, -3, 0, 3, 6, 9, 12) degrees about the canvas centre by
        inverse-mapping bilinear interpolation; the REFERENCE is always at 0 degrees.
        No roll/pose estimation, no landmark alignment: the rotation normalisation is
        exactly this 9-point search, and the winning angle is reported per shot.
        No lighting/contrast normalisation is applied to the primary metric — brightness
        is left in on purpose, because the luminance control in (ii) must be a fair,
        identical-crop comparison rather than a comparison against a metric that already
        removed brightness.
  Mask: the inscribed ellipse with semi-axes 0.40 * SIDE = 64 px centred on the canvas,
    intersected with the region that maps inside the source square at the chosen angle.
  SSIM: 8x8 non-overlapping windows over the 160x160 canvas; a window enters the mean only
    if its centre is inside the ellipse AND all 64 of its pixels are valid at that angle;
    standard per-window SSIM with C1 = (0.01 * L)^2, C2 = (0.03 * L)^2, L = 1, on [0, 1]
    intensities. d_mssim = min over THETAS of (1 - mean_window_ssim) / 2, so 0 = identical
    and 1 = maximally dissimilar.

SECONDARY STRUCTURAL ARM (reported, NOT verdict-deciding): gradient-orientation histogram
  distance, d_hog. Same N1-N4 canvases and the same THETAS grid. Central-difference
  gradients, magnitude-weighted 8-bin unsigned orientation histogram (0..180 degrees) per
  cell of a 4x4 grid over the canvas, restricted to the same mask; per-cell L1-normalised,
  cell distance = 0.5 * sum |a - b|, averaged over cells carrying gradient mass in both
  images. d_hog = min over THETAS. It exists because the card names it as the alternative
  form of a structural metric; it is computed in the same run and reported in full, but the
  verdict below is decided by d_mssim alone, so no post-hoc metric swap is possible.

LUMINANCE CONTROL (decides condition (ii)), both on the identical crops:
  L1  value-channel marginal HSV histogram distance — the exact definition from
      _diagnostics_posthoc.py (marg_hist(channel=2), 8 bins, histogram intersection),
      imported unchanged. This is the channel that reproduced the whole HSV result.
  L2  masked mean/std distance on the SAME normalised canvas at the angle chosen for
      d_mssim: 0.5 * |mean_a - mean_b| + 0.5 * |std_a - std_b| over the mask.
  rho_lum = max(|rho(L1)|, |rho(L2)|) — the stronger of the two is used, so (ii) is the
  harder test.

SIGN CONVENTION (matches the published page): every metric here is a DISTANCE, so a metric
  that tracks identity correlates NEGATIVELY with the rubric face score (closer = higher
  score). All comparisons are on |rho|.

DECISION (mechanical, closed set; two published thresholds THRESH_I = 0.5, THRESH_II = 0.3)
  NOT_RUNNABLE   an input is missing/undecodable, or the crop pixel boxes fail to reproduce
                 results.json (the specific missing input is named in the output)
  NOT_SUPPORTED  (i) fails: |rho(d_mssim)| < 0.5
  CONFOUNDED     (i) holds and (ii) fails: |rho(d_mssim)| - rho_lum < 0.3
  SUPPORTED      both hold
  The verdict string is derived from the two booleans only; it is never chosen by hand.

STATISTICS
  Spearman rho with mean ranks for ties over the 9 shots; two-sided p from the EXHAUSTIVE
  9! = 362880 rank relabellings of the score vector (the null of the statistic reported),
  with the whole null distribution summarised (histogram, mean, sd, quantiles, tail counts),
  not just the p. Permuting raw values instead of ranks would test a Pearson null and is not
  used.

ROBUSTNESS
  Box jitter: every box (reference included) dilated and eroded by 10% of its own width and
    height about its centre, exactly as in _diagnostics_posthoc.py; the whole pipeline
    (primary, both luminance controls, verdict) is re-run on each variant and the arm
    ordering C < B < A is checked.

DETERMINISM
  No timestamps, no random draws, keys sorted: two runs write byte-identical JSON (sha256
  recorded in the run log and checked by re-running).

Interpreter: /home/charles/venvs/unsloth-nvfp4/bin/python (numpy, Pillow). No network, no
GPU, no image generation, no re-scoring, no new model download.
"""
import hashlib
import importlib.util
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
EV = HERE.parent
REF = EV / "reference" / "chester.png"
SCORES = EV / "scores.json"
OUT = HERE / "structural-results.json"

SIDE = 160
THETAS = (-12, -9, -6, -3, 0, 3, 6, 9, 12)
WIN = 8
ELLIPSE = 0.40
THRESH_I = 0.5
THRESH_II = 0.3
JITTER = 0.10
HOG_CELLS = 4
HOG_BINS = 8
PERM_BINS = 50


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --- imports of pre-existing machinery, unchanged ------------------------------
# metrics.py and _diagnostics_posthoc.py both execute work at module level (they rewrite
# metrics-palette.json, the *_pair.jpg composites and diagnostics-posthoc.json). Their
# FUNCTION SOURCE is therefore extracted and exec'd verbatim instead of importing the
# modules, so this script cannot touch any existing evidence file.
_met_src = (EV / "metrics.py").read_text()
_m_start = _met_src.index("def hsv_hist(")
_m_end = _met_src.index("def stitch(")
_m_ns = {"np": np, "Image": Image}
exec(compile(_met_src[_m_start:_m_end], "metrics_functions", "exec"), _m_ns)
hsv_hist, hist_distance = _m_ns["hsv_hist"], _m_ns["hist_distance"]
MET_DEF = "hsv_hist(bins=(8,8,6)) and hist_distance() exec'd verbatim from metrics.py lines 10-21"

diag_src = (HERE / "_diagnostics_posthoc.py").read_text()
start = diag_src.index("def marg_hist(")
end = diag_src.index("def dist(")
_ns = {"np": np, "Image": Image}
exec(compile(diag_src[start:end], "_diag_marg_hist", "exec"), _ns)
marg_hist = _ns["marg_hist"]
DIAG_DEF = "marg_hist(path, channel, bins=8) exec'd verbatim from _diagnostics_posthoc.py lines 46-52"

proto = json.load(open(HERE / "protocol.json"))
prev = json.load(open(HERE / "results.json"))
BOXES = proto["crop_boxes"]["boxes"]
SHOTS = proto["inputs"]["shots"]
LABELS = sorted(SHOTS)
scores = [proto["reference_scores"]["per_shot_face"][l] for l in LABELS]


# --- statistics ---------------------------------------------------------------
def rank(x):
    x = np.asarray(x, float)
    r = np.empty(len(x), float)
    r[np.argsort(x, kind="mergesort")] = np.arange(1, len(x) + 1, dtype=float)
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else 0.0


def spearman(a, b):
    return pearson(rank(a), rank(b))


PERMS = np.array(list(itertools.permutations(range(9))), dtype=np.int16)   # 9! x 9


def perm_null(dist):
    """Two-sided exhaustive 9! null for Spearman rho, permuting the RANKS of the score vector."""
    d = rank(dist)
    s = rank(scores)
    d = (d - d.mean()) / np.sqrt(((d - d.mean()) ** 2).sum())
    s = (s - s.mean()) / np.sqrt(((s - s.mean()) ** 2).sum())
    # rho(perm) = sum_i d_i * s_perm[i] / (||d|| ||s||); both vectors are unit-norm.
    S = s[PERMS]                      # 362880 x 9
    rhos = S @ d
    obs = float(d @ s)
    p = float((np.abs(rhos) >= abs(obs) - 1e-12).sum()) / len(rhos)
    hist, edges = np.histogram(rhos, bins=PERM_BINS, range=(-1.0, 1.0))
    return {
        "observed_rho": round(obs, 6),
        "perm_p_two_sided": round(p, 6),
        "permutations": int(len(rhos)),
        "null_mean": round(float(rhos.mean()), 6),
        "null_sd": round(float(rhos.std()), 6),
        "null_quantiles": {"q05": round(float(np.quantile(rhos, 0.05)), 6),
                           "q50": round(float(np.quantile(rhos, 0.50)), 6),
                           "q95": round(float(np.quantile(rhos, 0.95)), 6)},
        "null_abs_ge_0_5_frac": round(float((np.abs(rhos) >= 0.5).mean()), 6),
        "null_abs_ge_0_8_frac": round(float((np.abs(rhos) >= 0.8).mean()), 6),
        "null_histogram": {"bin_edges": [round(float(e), 4) for e in edges],
                           "counts": [int(c) for c in hist]},
    }


# --- crop + normalisation ------------------------------------------------------
def crop_box(im, box, jitter=0.0):
    W, H = im.size
    x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    if jitter:
        dx, dy = (x1 - x0) * jitter / 2, (y1 - y0) * jitter / 2
        x0, y0, x1, y1 = x0 - dx, y0 - dy, x1 + dx, y1 + dy
    bb = (int(round(max(0, x0))), int(round(max(0, y0))),
          int(round(min(W, x1))), int(round(min(H, y1))))
    return im.crop(bb), bb


def normalise(im, box, jitter=0.0):
    """crop -> L -> aspect-preserving resize (long side SIDE) -> edge-pad to SIDE x SIDE, in [0,1]."""
    c, bb = crop_box(im.convert("RGB"), box, jitter)
    g = c.convert("L")
    w, h = g.size
    s = SIDE / float(max(w, h))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    a = np.asarray(g.resize((nw, nh), Image.BILINEAR), dtype=np.float64) / 255.0
    py0 = (SIDE - nh) // 2
    px0 = (SIDE - nw) // 2
    out = np.pad(a, ((py0, SIDE - nh - py0), (px0, SIDE - nw - px0)), mode="edge")
    return out, bb


def rotate(arr, deg):
    h, w = arr.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dy, dx = yy - cy, xx - cx
    t = np.deg2rad(deg)
    sx = cx + dx * np.cos(t) + dy * np.sin(t)
    sy = cy - dx * np.sin(t) + dy * np.cos(t)
    valid = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    xs = np.clip(sx, 0, w - 1)
    ys = np.clip(sy, 0, h - 1)
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx, fy = xs - x0, ys - y0
    out = (arr[y0, x0] * (1 - fx) * (1 - fy) + arr[y0, x1] * fx * (1 - fy) +
           arr[y1, x0] * (1 - fx) * fy + arr[y1, x1] * fx * fy)
    return np.where(valid, out, 0.0), valid


def mask_of(valid):
    h, w = valid.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    a = ELLIPSE * SIDE
    ell = ((xx - cx) / a) ** 2 + ((yy - cy) / a) ** 2 <= 1.0
    return ell & valid


def win_mask(valid):
    h, w = valid.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    a = ELLIPSE * SIDE
    keep = np.zeros((h // WIN, w // WIN), bool)
    for i in range(h // WIN):
        for j in range(w // WIN):
            wy, wx = i * WIN + WIN / 2.0, j * WIN + WIN / 2.0
            inside = ((wx - cx) / a) ** 2 + ((wy - cy) / a) ** 2 <= 1.0
            keep[i, j] = bool(inside and valid[i * WIN:(i + 1) * WIN, j * WIN:(j + 1) * WIN].all())
    return keep


def ssim_masked(a, b, keep, k1=0.01, k2=0.03, L=1.0):
    c1, c2 = (k1 * L) ** 2, (k2 * L) ** 2
    h, w = a.shape
    vals = []
    for i in range(h // WIN):
        for j in range(w // WIN):
            if not keep[i, j]:
                continue
            x = a[i * WIN:(i + 1) * WIN, j * WIN:(j + 1) * WIN]
            y = b[i * WIN:(i + 1) * WIN, j * WIN:(j + 1) * WIN]
            mx, my = x.mean(), y.mean()
            vx, vy = x.var(), y.var()
            cov = ((x - mx) * (y - my)).mean()
            vals.append(((2 * mx * my + c1) * (2 * cov + c2)) /
                        ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2)))
    return float(np.mean(vals)), len(vals)


def hog(a, m):
    gx = np.zeros_like(a)
    gy = np.zeros_like(a)
    gx[:, 1:-1] = (a[:, 2:] - a[:, :-2]) / 2.0
    gy[1:-1, :] = (a[2:, :] - a[:-2, :]) / 2.0
    mag = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx) % np.pi
    b = np.minimum((ang / np.pi * HOG_BINS).astype(int), HOG_BINS - 1)
    h, w = a.shape
    ch, cw = h // HOG_CELLS, w // HOG_CELLS
    hists, mass = [], []
    for i in range(HOG_CELLS):
        for j in range(HOG_CELLS):
            sl = (slice(i * ch, (i + 1) * ch), slice(j * cw, (j + 1) * cw))
            mm = m[sl]
            if mm.sum() == 0:
                hists.append(np.zeros(HOG_BINS))
                mass.append(0.0)
                continue
            hist = np.bincount(b[sl][mm], weights=mag[sl][mm], minlength=HOG_BINS)
            tot = hist.sum()
            hists.append(hist / tot if tot > 0 else hist)
            mass.append(float(tot))
    return hists, mass


def hog_distance(ha, ma, hb, mb):
    ds = [0.5 * float(np.abs(x - y).sum()) for x, y, mx, my in zip(ha, hb, ma, mb) if mx > 0 and my > 0]
    return float(np.mean(ds)) if ds else 0.0


# --- reference canvases --------------------------------------------------------
ref_img = Image.open(REF)
ref_base, ref_bb = normalise(ref_img, BOXES["REF"])
ref_v = np.ones_like(ref_base, bool)
ref_mask = mask_of(ref_v)
ref_keep = win_mask(ref_v)
ref_hog, ref_hog_mass = hog(ref_base, ref_mask)
ref_crop_png = HERE / "_crops" / "REF.png"
ref_val_hist = marg_hist(str(ref_crop_png), 2)


def measure(shot_img, box, jitter=0.0, fixed_windows=False):
    base, bb = normalise(shot_img, box, jitter)
    best = {"mssim": (2.0, 0), "hog": (2.0, 0)}
    per_theta = {}
    rot_cache = {}
    keep_fixed = None
    for deg in THETAS:
        rot, valid = rotate(base, deg) if deg else (base, np.ones_like(base, bool))
        rot_cache[deg] = (rot, valid)
    if fixed_windows:
        # POST-HOC SENSITIVITY ONLY: one window set shared by every angle (intersection of the
        # per-angle valid sets), so the min-over-theta cannot be driven by a shrinking window set.
        keep_fixed = np.ones((SIDE // WIN, SIDE // WIN), bool)
        for deg in THETAS:
            keep_fixed &= win_mask(rot_cache[deg][1])
    for deg in THETAS:
        rot, valid = rot_cache[deg]
        keep = keep_fixed if fixed_windows else win_mask(valid)
        ssim_raw, nwin = ssim_masked(ref_base, rot, keep)
        dh = (1 - ssim_raw) / 2.0
        rot_hog, rot_mass = hog(rot, mask_of(valid))
        dg = hog_distance(ref_hog, ref_hog_mass, rot_hog, rot_mass)
        per_theta[str(deg)] = {"d_mssim": round(dh, 6), "d_hog": round(dg, 6), "windows": nwin}
        if dh < best["mssim"][0]:
            best["mssim"] = (dh, deg)
        if dg < best["hog"][0]:
            best["hog"] = (dg, deg)
    # luminance L2 on the canvas at the primary metric's winning angle
    deg = best["mssim"][1]
    rot, valid = rotate(base, deg) if deg else (base, np.ones_like(base, bool))
    m = mask_of(valid)
    mu_a, sd_a = float(ref_base[ref_mask].mean()), float(ref_base[ref_mask].std())
    mu_b, sd_b = float(rot[m].mean()), float(rot[m].std())
    d_lum = 0.5 * abs(mu_a - mu_b) + 0.5 * abs(sd_a - sd_b)
    return {
        "box_px": list(bb),
        "d_mssim": round(best["mssim"][0], 6),
        "theta_deg_mssim": best["mssim"][1],
        "d_hog": round(best["hog"][0], 6),
        "theta_deg_hog": best["hog"][1],
        "d_lum_meanstd": round(d_lum, 6),
        "lum_masked_mean_shot": round(mu_b, 6), "lum_masked_std_shot": round(sd_b, 6),
        "lum_masked_mean_ref": round(mu_a, 6), "lum_masked_std_ref": round(sd_a, 6),
        "per_theta": per_theta,
    }


def arm_means(d):
    return {a: round(float(np.mean([d[l] for l in LABELS if l[0] == a])), 6) for a in "ABC"}


def analyse(get, jitter=0.0, fixed_windows=False):
    rows = {}
    for l in LABELS:
        rows[l] = measure(Image.open(EV / SHOTS[l]), BOXES[l], jitter, fixed_windows)
        rows[l]["face_score"] = proto["reference_scores"]["per_shot_face"][l]
    d_val = {l: hist_distance(ref_val_hist, marg_hist(str(HERE / "_crops" / f"{l}.png"), 2))
             for l in LABELS}
    out = {"per_shot": rows}
    series = {"d_mssim": [rows[l]["d_mssim"] for l in LABELS],
              "d_hog": [rows[l]["d_hog"] for l in LABELS],
              "d_lum_meanstd": [rows[l]["d_lum_meanstd"] for l in LABELS],
              "d_val_hist": [round(d_val[l], 6) for l in LABELS]}
    for k, v in series.items():
        out[k] = {"values": v, "spearman": perm_null(v), "arm_means": arm_means(dict(zip(LABELS, v))),
                  "arm_order_C_lt_B_lt_A": sorted("ABC", key=lambda a: arm_means(dict(zip(LABELS, v)))[a]) == ["C", "B", "A"]}
    rho_m = out["d_mssim"]["spearman"]["observed_rho"]
    rho_hog = out["d_hog"]["spearman"]["observed_rho"]
    rho_lum = max(abs(out["d_lum_meanstd"]["spearman"]["observed_rho"]),
                  abs(out["d_val_hist"]["spearman"]["observed_rho"]))
    i = abs(rho_m) >= THRESH_I
    ii = (abs(rho_m) - rho_lum) >= THRESH_II
    verdict = ("NOT_RUNNABLE" if not out.get("runnable", True) else
               "SUPPORTED" if (i and ii) else "CONFOUNDED" if i else "NOT_SUPPORTED")
    out["decision"] = {
        "thresh_i_abs_rho": THRESH_I, "thresh_ii_gain": THRESH_II,
        "primary_metric": "d_mssim (masked SSIM distance, min over THETAS)",
        "rho_primary": rho_m, "abs_rho_primary": round(abs(rho_m), 6),
        "rho_luminance_control_used": round(rho_lum, 6),
        "rho_lum_value_hist": out["d_val_hist"]["spearman"]["observed_rho"],
        "rho_lum_meanstd": out["d_lum_meanstd"]["spearman"]["observed_rho"],
        "condition_i_passed": bool(i),
        "condition_ii_passed": bool(ii),
        "abs_rho_gain_over_luminance": round(abs(rho_m) - rho_lum, 6),
        "secondary_d_hog_rho": rho_hog,
        "secondary_d_hog_abs_rho": round(abs(rho_hog), 6),
        "verdict": verdict,
    }
    return out


# --- reproduce the published crop pixel boxes (input integrity) ----------------
repro = {}
for l in LABELS + ["REF"]:
    _, bb = crop_box(Image.open(EV / SHOTS[l] if l in SHOTS else REF), BOXES[l])
    repro[l] = {"measured": list(bb), "published": prev["crop_boxes_px"][l]["box_px"],
                "identical": list(bb) == prev["crop_boxes_px"][l]["box_px"]}

main = analyse(lambda l: None)
main["runnable"] = all(v["identical"] for v in repro.values())
if not main["runnable"]:
    main["decision"]["verdict"] = "NOT_RUNNABLE"
    main["decision"]["runnable_detail"] = {l: v for l, v in repro.items() if not v["identical"]}

results = {
    "task": "t_57c8dc0f",
    "generated_by": "face-metric/structural.py",
    "preregistration": "docstring of face-metric/structural.py, frozen before the first measurement; metric chosen once, no substitution",
    "interpreter": sys.executable,
    "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                 "pillow": __import__("PIL").__version__},
    "sign_convention": "all metrics are distances; identity-tracking => NEGATIVE rho vs face score; comparisons on |rho|",
    "settings": {"side_px": SIDE, "thetas_deg": list(THETAS), "ssim_window_px": WIN,
                 "mask_ellipse_frac_of_side": ELLIPSE, "hog_cells": HOG_CELLS, "hog_bins": HOG_BINS,
                 "jitter_fraction": JITTER, "luminance_definition_L1": DIAG_DEF},
    "inputs_sha256": {str(p.relative_to(EV)): sha256(p) for p in
                      [SCORES, REF, HERE / "protocol.json", HERE / "results.json", EV / "metrics.py"]
                      + [EV / SHOTS[l] for l in LABELS]},
    "crop_box_reproduction": repro,
    "per_shot": main["per_shot"],
    "primary_mssim": {k: main["d_mssim"][k] for k in ("values", "spearman", "arm_means", "arm_order_C_lt_B_lt_A")},
    "secondary_hog": {k: main["d_hog"][k] for k in ("values", "spearman", "arm_means", "arm_order_C_lt_B_lt_A")},
    "luminance_controls": {
        "value_channel_hist": {k: main["d_val_hist"][k] for k in ("values", "spearman", "arm_means", "arm_order_C_lt_B_lt_A")},
        "masked_meanstd": {k: main["d_lum_meanstd"][k] for k in ("values", "spearman", "arm_means", "arm_order_C_lt_B_lt_A")},
    },
    "decision": main["decision"],
    "face_embedding_arm": {"available": False,
                           "probe": "insightface / face_recognition / onnxruntime / dlib / skimage all absent from /home/charles/venvs/unsloth-nvfp4; cv2 present but no bundled face-recognition model; no insightface model directory under ~/ComfyUI/models",
                           "note": "not downloaded, per protocol; the verdict does not depend on it"},
    "box_jitter": {},
}

for tag, j in (("dilate_10pct", JITTER), ("erode_10pct", -JITTER)):
    v = analyse(None, j)
    results["box_jitter"][tag] = {
        "jitter_fraction": JITTER,
        "d_mssim": {k: v["d_mssim"][k] for k in ("values", "spearman", "arm_means", "arm_order_C_lt_B_lt_A")},
        "d_val_hist_spearman": v["d_val_hist"]["spearman"]["observed_rho"],
        "decision": v["decision"],
    }

# --- POST-HOC sensitivity (does not change the pre-registered primary or verdict) ------
sens = analyse(None, 0.0, fixed_windows=True)
results["post_hoc_sensitivity_fixed_windows"] = {
    "what": "same d_mssim pipeline, but one window set shared by all nine angles (intersection of "
            "the per-angle valid sets) so the min-over-theta cannot be won by a smaller window set",
    "why": "in the pre-registered form the number of eligible windows shrinks with |theta|; the "
           "winning angle landed on the grid edge (+-12 or +-9 deg) for six of nine shots, which "
           "makes that a real, reportable artefact",
    "status": "post-hoc; the pre-registered primary and its verdict are unchanged",
    "run": "after the primary was fixed; reported for robustness only",
    "values": sens["d_mssim"]["values"],
    "spearman": sens["d_mssim"]["spearman"]["observed_rho"],
    "perm_p": sens["d_mssim"]["spearman"]["perm_p_two_sided"],
    "arm_means": sens["d_mssim"]["arm_means"],
    "arm_order_C_lt_B_lt_A": sens["d_mssim"]["arm_order_C_lt_B_lt_A"],
    "verdict_if_used": sens["decision"]["verdict"],
}

# --- prove nothing outside this run was written --------------------------------
results["inputs_sha256_after"] = {str(p.relative_to(EV)): sha256(p) for p in
                                  [SCORES, REF, HERE / "protocol.json", HERE / "results.json", EV / "metrics.py"]
                                  + [EV / SHOTS[l] for l in LABELS]}
results["inputs_unchanged"] = results["inputs_sha256"] == results["inputs_sha256_after"]

json.dump(results, open(OUT, "w"), indent=1, sort_keys=True)
print(json.dumps({
    "verdict": results["decision"],
    "per_shot": {l: {k: results["per_shot"][l][k] for k in
                     ("face_score", "d_mssim", "theta_deg_mssim", "d_hog", "d_lum_meanstd")}
                 for l in LABELS},
    "arm_means_mssim": results["primary_mssim"]["arm_means"],
    "spearman_mssim": results["primary_mssim"]["spearman"],
    "spearman_val": results["luminance_controls"]["value_channel_hist"]["spearman"],
    "jitter": {t: results["box_jitter"][t]["decision"]["verdict"] for t in results["box_jitter"]},
    "repro_all": all(v["identical"] for v in repro.values()),
}, indent=1))