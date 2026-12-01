#!/usr/bin/env python3
"""IR-04 face-region identity metric (kanban t_7940bfa6).

Reads the frozen protocol.json (crop boxes, metric definitions, decision rule) and computes,
for each of the 9 scored stills against reference/chester.png:
  1. whole-frame HSV histogram-intersection distance  (baseline; must reproduce metrics-palette.json)
  2. head-crop HSV histogram-intersection distance     (same imported maths, applied to the crop)
  3. head-crop grayscale SSIM distance                 (resize 128x128, 8x8 windows, (1-ssim)/2)

then reports per-arm means and Spearman rho vs the VLM rubric face score, with an exhaustive
permutation p-value, and applies the pre-registered decision rule.

Interpreter used: /home/charles/venvs/unsloth-nvfp4/bin/python  (numpy 2.4.6, PIL 13.0.0, cv2 5.1.0)
The hist functions are imported from ../metrics.py, not re-implemented.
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
EV = HERE.parent                     # Website/evidence/ir04-video-consistency
REF = EV / "reference" / "chester.png"
CROPS = HERE / "_crops"
CROPS.mkdir(exist_ok=True)

PROTO = json.load(open(HERE / "protocol.json"))
BOXES = PROTO["crop_boxes"]["boxes"]
SHOTS = PROTO["inputs"]["shots"]
FACE_SCORE = PROTO["reference_scores"]["per_shot_face"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- import the existing metric module unchanged ------------------------------
# metrics.py has module-level side effects (rewrites metrics-palette.json and the *_pair.jpg
# composites). Hash everything it can touch first so we can prove the import changed nothing.
TOUCHED = [EV / "metrics-palette.json"] + sorted((EV / "shots").glob("*_pair.jpg"))
before = {str(p): sha256(p) for p in TOUCHED if p.exists()}
published = json.load(open(EV / "metrics-palette.json"))   # read BEFORE the import rewrite

spec = importlib.util.spec_from_file_location("ir04_metrics", EV / "metrics.py")
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)

after = {str(p): sha256(p) for p in TOUCHED if p.exists()}
import_side_effects = {
    "files_checked": len(before),
    "changed_by_import": [p for p in before if before[p] != after.get(p)],
    "identical": all(before[p] == after.get(p) for p in before),
}

# --- crops --------------------------------------------------------------------
crop_paths, crop_shapes = {}, {}
for label, rel in SHOTS.items():
    im = Image.open(EV / rel).convert("RGB")
    W, H = im.size
    x0, y0, x1, y1 = BOXES[label]
    bb = (int(round(x0 * W)), int(round(y0 * H)), int(round(x1 * W)), int(round(y1 * H)))
    c = im.crop(bb)
    out = CROPS / f"{label}.png"
    c.save(out)
    crop_paths[label] = out
    crop_shapes[label] = {"source_px": [W, H], "box_px": list(bb), "crop_px": [c.width, c.height]}

ref_c = Image.open(REF).convert("RGB")
W, H = ref_c.size
x0, y0, x1, y1 = BOXES["REF"]
ref_bb = (int(round(x0 * W)), int(round(y0 * H)), int(round(x1 * W)), int(round(y1 * H)))
ref_crop = CROPS / "REF.png"
ref_c.crop(ref_bb).save(ref_crop)
crop_shapes["REF"] = {"source_px": [W, H], "box_px": list(ref_bb),
                      "crop_px": list(Image.open(ref_crop).size)}

# --- metrics 2 and 3 ----------------------------------------------------------
def ssim_distance(a_path, b_path, size=128, win=8, k1=0.01, k2=0.03, L=1.0):
    """Windowed grayscale SSIM -> (1 - mean_ssim)/2. Plain numpy, no scipy/skimage."""
    def prep(p):
        g = Image.open(p).convert("L").resize((size, size), Image.BILINEAR)
        return np.asarray(g, dtype=np.float64) / 255.0
    a, b = prep(a_path), prep(b_path)
    c1, c2 = (k1 * L) ** 2, (k2 * L) ** 2
    vals = []
    for i in range(0, size, win):
        for j in range(0, size, win):
            x, y = a[i:i + win, j:j + win], b[i:i + win, j:j + win]
            mx, my = x.mean(), y.mean()
            vx, vy = x.var(), y.var()
            cov = ((x - mx) * (y - my)).mean()
            vals.append(((2 * mx * my + c1) * (2 * cov + c2)) /
                        ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2)))
    return 1.0 - float(np.mean(vals)), float(np.mean(vals))


ref_hist = metrics.hsv_hist(str(REF))
ref_crop_hist = metrics.hsv_hist(str(ref_crop))

rows = {}
for label, rel in SHOTS.items():
    shot = EV / rel
    whole = metrics.hist_distance(ref_hist, metrics.hsv_hist(str(shot)))
    face = metrics.hist_distance(ref_crop_hist, metrics.hsv_hist(str(crop_paths[label])))
    ssim_d, ssim_raw = ssim_distance(ref_crop, crop_paths[label])
    rows[label] = {
        "arm": label[0],
        "shot": "S" + label[-1],
        "file": rel,
        "face_score": FACE_SCORE[label],
        "d_whole_frame_hsv": round(whole, 4),
        "d_face_crop_hsv": round(face, 4),
        "ssim_raw": round(ssim_raw, 4),
        "d_face_crop_ssim": round((1 - ssim_raw) / 2, 4),
        "published_whole_frame": published.get(os.path.basename(rel)),
        "reproduces_published": abs(whole - published[os.path.basename(rel)]) < 1e-4,
        "crop": crop_shapes[label],
    }

# --- arm means ----------------------------------------------------------------
def mean_of(key, arm):
    return float(np.mean([r[key] for r in rows.values() if r["arm"] == arm]))

arms = ["A", "B", "C"]
means = {a: {k: round(mean_of(k, a), 4) for k in
             ("d_whole_frame_hsv", "d_face_crop_hsv", "d_face_crop_ssim")} for a in arms}
means_face_score = {a: PROTO["reference_scores"]["arm_means_face"][a] for a in arms}


# --- Spearman + exhaustive permutation p --------------------------------------
def rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(1, len(x) + 1, dtype=float)
    for v in np.unique(x):                      # mean ranks for ties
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


def perm_p(dist, score, observed):
    """Two-sided exhaustive permutation p for Spearman rho over all 9! relabellings.

    Permutes the RANKS of the score vector (mean ranks for ties), so the null distribution is
    that of the rank statistic actually reported. Permuting the raw values instead would test a
    Pearson null and does not give a valid p for rho. (An earlier draft did that and reported
    0.0167 for the head-crop distance; the rank-based p is 0.0222.)
    """
    d = rank(dist)
    s = rank(score)
    d = d - d.mean()
    sd = np.sqrt((d * d).sum())
    s = s - s.mean()
    ss = np.sqrt((s * s).sum())
    hits, total = 0, 0
    for perm in itertools.permutations(range(len(s))):
        rho = float((d * s[list(perm)]).sum() / (sd * ss))
        hits += abs(rho) >= abs(observed) - 1e-12
        total += 1
    return hits / total, total


labels = list(rows)
scores = [rows[l]["face_score"] for l in labels]
stats = {}
for key in ("d_whole_frame_hsv", "d_face_crop_hsv", "d_face_crop_ssim"):
    dist = [rows[l][key] for l in labels]
    rho = spearman(dist, scores)
    p, n = perm_p(dist, scores, rho)
    stats[key] = {"spearman_rho_vs_face_score": round(rho, 4),
                  "perm_p_two_sided": round(p, 4), "permutations": n}

# --- decision rule ------------------------------------------------------------
rho_whole = stats["d_whole_frame_hsv"]["spearman_rho_vs_face_score"]
rho_face = stats["d_face_crop_hsv"]["spearman_rho_vs_face_score"]
cond1 = rho_face <= rho_whole - 0.3
order = sorted(arms, key=lambda a: means[a]["d_face_crop_hsv"])
cond2 = order == ["C", "B", "A"]
cond2_ssim = sorted(arms, key=lambda a: means[a]["d_face_crop_ssim"]) == ["C", "B", "A"]

verdict = {
    "condition_1_rho_gain": {
        "rule": "rho(face_crop) <= rho(whole_frame) - 0.3",
        "rho_whole_frame": rho_whole, "rho_face_crop": rho_face,
        "gain": round(rho_face - rho_whole, 4), "passed": bool(cond1),
    },
    "condition_2_arm_order": {
        "rule": "mean face-crop distance orders C < B < A",
        "observed_order": order,
        "means": {a: means[a]["d_face_crop_hsv"] for a in arms},
        "passed": bool(cond2),
        "ssim_variant_order": sorted(arms, key=lambda a: means[a]["d_face_crop_ssim"]),
        "ssim_variant_passed": bool(cond2_ssim),
    },
    "adopted": bool(cond1 and cond2),
}

a_s1 = rows["A_S1"]
a_face = [rows[f"A_S{i}"]["d_face_crop_hsv"] for i in (1, 2, 3)]
b_face = [rows[f"B_S{i}"]["d_face_crop_hsv"] for i in (1, 2, 3)]
c_face = [rows[f"C_S{i}"]["d_face_crop_hsv"] for i in (1, 2, 3)]
rank_face = sorted(labels, key=lambda l: rows[l]["d_face_crop_hsv"])
rank_whole = sorted(labels, key=lambda l: rows[l]["d_whole_frame_hsv"])
a_s1_check = {
    "whole_frame": a_s1["d_whole_frame_hsv"],
    "face_crop": a_s1["d_face_crop_hsv"],
    "arm_A_face_range": [min(a_face), max(a_face)],
    "arm_B_face_range": [min(b_face), max(b_face)],
    "arm_C_face_range": [min(c_face), max(c_face)],
    "rank_by_whole_frame": rank_whole.index("A_S1") + 1,
    "rank_by_face_crop": rank_face.index("A_S1") + 1,
    "whole_frame_ranking_farthest_first": rank_whole[::-1],
    "face_crop_ranking_farthest_first": rank_face[::-1],
    "worse_than_every_B_and_C_shot": a_s1["d_face_crop_hsv"] > max(b_face + c_face),
    "interpretation": (
        "the head crop cuts A_S1's distance from 0.869 to "
        f'{a_s1["d_face_crop_hsv"]:.3f} but it stays the farthest of the nine shots '
        f'(rank {rank_face.index("A_S1") + 1} of 9 both before and after), i.e. the crop removes most of the '
        "background penalty without rescuing arm A's identity")}

results = {
    "task": "t_7940bfa6",
    "generated_by": "face-metric/measure.py",
    "interpreter": sys.executable,
    "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                 "pillow": __import__("PIL").__version__},
    "protocol": "protocol.json (crop boxes, metric definitions and decision rule frozen before measuring)",
    "crop_boxes_px": crop_shapes,
    "per_shot": dict(sorted(rows.items())),
    "arm_means": means,
    "arm_means_face_score": means_face_score,
    "spearman": stats,
    "decision": verdict,
    "a_s1_identity_failure_check": a_s1_check,
    "import_side_effects": import_side_effects,
}

json.dump(results, open(HERE / "results.json", "w"), indent=1)

print(json.dumps({"import_side_effects": import_side_effects,
                  "per_shot": {k: {m: v[m] for m in ("face_score", "d_whole_frame_hsv",
                                                     "d_face_crop_hsv", "d_face_crop_ssim",
                                                     "reproduces_published")}
                              for k, v in results["per_shot"].items()},
                  "arm_means": means, "spearman": stats, "decision": verdict,
                  "a_s1": a_s1_check}, indent=1))