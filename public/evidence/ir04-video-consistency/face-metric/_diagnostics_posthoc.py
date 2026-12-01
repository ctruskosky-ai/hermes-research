#!/usr/bin/env python3
"""POST-HOC DIAGNOSTICS for the adopted head-crop metric (kanban t_7940bfa6).

These do NOT change the pre-registered result in results.json. They ask a different,
follow-up question that the pre-registered test cannot answer: *what* inside the head
crop is the adopted distance actually measuring?

  1. Per-channel decomposition: H, S and V marginals of the frozen crops, each scored with
     the same histogram-intersection distance as metrics.hist_distance.
  2. Hair-stripped variant: drop the top HAIR_FRAC of each frozen crop (the hair mass) and
     re-run the same full HSV distance on what is left (face + some neck/shirt).
  3. Box jitter robustness: dilate and erode every frozen box by JITTER of its own width/
     height about its centre and re-check the arm ordering C < B < A and the rho gain.
     This probes whether the adopted ordering is knife-edge on a hand-set parameter.

Writes diagnostics-posthoc.json. Interpreted with
/home/charles/venvs/unsloth-nvfp4/bin/python (numpy 2.4.6, Pillow 13.0.0).
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
EV = HERE.parent
REF = EV / "reference" / "chester.png"
REF_CROP = HERE / "_crops" / "REF.png"
HAIR_FRAC = 0.40          # top 40% of each frozen head box = hair mass, dropped in variant 2
JITTER = 0.10             # +/-10% of box extent about centre, in variant 3

spec = importlib.util.spec_from_file_location("ir04_metrics", EV / "metrics.py")
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)

proto = json.load(open(HERE / "protocol.json"))
res = json.load(open(HERE / "results.json"))
boxes = proto["crop_boxes"]["boxes"]
shots = proto["inputs"]["shots"]
face_score = proto["reference_scores"]["per_shot_face"]
labels = sorted(shots)
scores = [face_score[l] for l in labels]


def marg_hist(path, channel, bins=8):
    """Marginal histogram of one HSV channel, normalised. Same binning grid as metrics.hsv_hist."""
    im = Image.open(path).convert("RGB").resize((256, 256))
    arr = np.asarray(im.convert("HSV"), dtype=np.float64)[..., channel]
    idx = (arr / 255.0 * (bins - 1e-6)).astype(int)
    h = np.bincount(idx.ravel(), minlength=bins).astype(np.float64)
    return h / h.sum()


def dist(a, b):
    return 1.0 - float(np.minimum(a, b).sum())


def rank_avg(x):
    x = np.asarray(x, float)
    r = np.empty(len(x))
    r[x.argsort()] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    a, b = rank_avg(x), rank_avg(y)
    a, b = a - a.mean(), b - b.mean()
    return float(a.dot(b) / np.sqrt(a.dot(a) * b.dot(b)))


def arm_mean(d):
    return {arm: round(float(np.mean([d[i] for i, l in enumerate(labels) if l[0] == arm])), 4)
            for arm in "ABC"}


def order_ok(d):
    m = arm_mean(d)
    return sorted("ABC", key=lambda a: m[a]) == ["C", "B", "A"]


out = {}

# --- 1. per-channel decomposition on the frozen crops -------------------------
chan = {}
for ci, name in enumerate(("hue", "sat", "val")):
    ref_h = marg_hist(REF_CROP, ci)
    d = [dist(ref_h, marg_hist(HERE / "_crops" / f"{l}.png", ci)) for l in labels]
    chan[name] = {"per_shot": {l: round(v, 4) for l, v in zip(labels, d)},
                  "spearman_rho_vs_face_score": round(spearman(d, scores), 4),
                  "arm_means": arm_mean(d), "arm_order_C_lt_B_lt_A": order_ok(d)}
out["channel_decomposition"] = chan

# --- 2. hair-stripped variant ------------------------------------------------
ref_im = Image.open(REF_CROP).convert("RGB")
rh = int(round(ref_im.height * HAIR_FRAC))
ref_strip = ref_im.crop((0, rh, ref_im.width, ref_im.height))
p_strip_ref = HERE / "_crops" / "_REF_stripped.png"
ref_strip.save(p_strip_ref)
ref_hist = metrics.hsv_hist(str(p_strip_ref))
d_strip = []
for l in labels:
    im = Image.open(HERE / "_crops" / f"{l}.png").convert("RGB")
    h = int(round(im.height * HAIR_FRAC))
    p = HERE / "_crops" / f"_{l}_stripped.png"
    im.crop((0, h, im.width, im.height)).save(p)
    d_strip.append(metrics.hist_distance(ref_hist, metrics.hsv_hist(str(p))))
out["hair_stripped"] = {"hair_frac_dropped": HAIR_FRAC,
                        "per_shot": {l: round(v, 4) for l, v in zip(labels, d_strip)},
                        "spearman_rho_vs_face_score": round(spearman(d_strip, scores), 4),
                        "arm_means": arm_mean(d_strip), "arm_order_C_lt_B_lt_A": order_ok(d_strip)}
rho_whole = res["spearman"]["d_whole_frame_hsv"]["spearman_rho_vs_face_score"]
out["hair_stripped"]["rho_gain_vs_whole_frame"] = round(
    spearman(d_strip, scores) - rho_whole, 4)

# --- 3. box jitter robustness ------------------------------------------------
jit = {}
for sign, tag in ((1.0, "dilate_10pct"), (-1.0, "erode_10pct")):
    def jitter_box(im, box):
        W, H = im.size
        x0, y0, x1, y1 = box[0] * W, box[1] * H, box[2] * W, box[3] * H
        dx, dy = (x1 - x0) * JITTER * sign / 2, (y1 - y0) * JITTER * sign / 2
        return im.crop((int(max(0, x0 - dx)), int(max(0, y0 - dy)),
                        int(min(W, x1 + dx)), int(min(H, y1 + dy))))
    ref_j = jitter_box(Image.open(REF).convert("RGB"), boxes["REF"])
    pj = HERE / "_crops" / f"_REF_{tag}.png"
    ref_j.save(pj)
    ref_hist = metrics.hsv_hist(str(pj))
    d = []
    for l in labels:
        im = Image.open(EV / shots[l]).convert("RGB")
        p = HERE / "_crops" / f"_{l}_{tag}.png"
        jitter_box(im, boxes[l]).save(p)
        d.append(metrics.hist_distance(ref_hist, metrics.hsv_hist(str(p))))
    jit[tag] = {"per_shot": {l: round(v, 4) for l, v in zip(labels, d)},
                "spearman_rho_vs_face_score": round(spearman(d, scores), 4),
                "arm_means": arm_mean(d), "arm_order_C_lt_B_lt_A": order_ok(d),
                "rho_gain_vs_whole_frame": round(spearman(d, scores) - rho_whole, 4)}
out["box_jitter"] = {"jitter_fraction": JITTER, "variants": jit}

out["note"] = ("Post-hoc diagnostics, run after the pre-registered result was fixed. They do not "
               "alter results.json or the adopted verdict; they characterise what the adopted "
               "distance responds to. Hair-stripping and box jitter are hand-set parameters in "
               "the same sense as the original boxes.")

json.dump(out, open(HERE / "diagnostics-posthoc.json", "w"), indent=1)
print(json.dumps(out, indent=1))