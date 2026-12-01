#!/usr/bin/env python3
"""IR-04 epanaphora holdout: fit published-feature models on constructed fit
labels, build the union-top pool on the test fragment, score after labeling.

Mirrors Dubremetz & Nivre 2018 §4.3: models trained with assumed-negative
unlabeled candidates; evaluation pool = union of top-K per system; positives
= both-annotator True; Borderline->False; Duplicate excluded.
"""
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

K = 45  # top-K per system for the evaluation pool (scaled from paper's 200)

CONFIGS = {
    "baseline": ["n_sent", "strong_punct", "avg_len"],
    "best_minus_length_dos": ["n_sent", "strong_punct", "dos"],
    "all_features": ["n_sent", "strong_punct", "avg_len", "start_sim_lemma",
                     "end_sim_lemma", "end_sim_tag", "dos"],
    "dos_only": ["dos"],
}


def load(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            out.append(json.loads(ln))
    return out


def feat(c, fs):
    return [float(c.get(f) or 0.0) for f in fs]


def fit_labels(cands, labels, dup_ids):
    """labels: dict id -> True/False (both-True already applied). Duplicates dropped."""
    keep = [c for c in cands if c["id"] not in dup_ids]
    y = [1 if labels.get(c["id"], False) else 0 for c in keep]
    return keep, np.array(y)


def train_models(cands, labels, dup_ids):
    models = {}
    for name, fs in CONFIGS.items():
        keep, y = fit_labels(cands, labels, dup_ids)
        X = np.array([feat(c, fs) for c in keep])
        sc = StandardScaler().fit(X)
        lr = LogisticRegression(max_iter=2000).fit(sc.transform(X), y)
        models[name] = (lr, sc, fs)
    return models


def rank_top(models, cands, k):
    pool = {}
    per = {}
    for name, (lr, sc, fs) in models.items():
        X = np.array([feat(c, fs) for c in cands])
        p = lr.predict_proba(sc.transform(X))[:, 1]
        order = np.argsort(-p)[:k]
        per[name] = [(cands[i]["id"], float(p[i])) for i in order]
        for i in order:
            cid = cands[i]["id"]
            pool[cid] = max(pool.get(cid, 0.0), float(p[i]))
    return pool, per


def prf(scores, gold):
    """scores: dict id->prob; gold: dict id->bool over the SAME pool ids."""
    ids = list(gold.keys())
    order = sorted(ids, key=lambda i: -scores.get(i, -1))
    P = sum(1 for i in ids if gold[i])
    tp = fp = 0
    aps = []
    for r, i in enumerate(order, 1):
        if gold[i]:
            tp += 1
            aps.append(tp / (tp + fp))
        else:
            fp += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / P if P else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    ap = sum(aps) / P if P else 0.0
    return dict(tp=tp, fp=fp, pos=P, precision=round(prec, 4),
                recall=round(rec, 4), f1=round(f1, 4), avg_precision=round(ap, 4))


def kappa(a, b):
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    stage = sys.argv[1]
    tr = load("candidates_train.jsonl")
    te = load("candidates_test.jsonl")

    if stage == "fitpool":
        # sample ~90 Strommer-preselected train candidates (paper's fit design)
        import random
        rng = random.Random(20261129)
        pre = [c for c in tr if c["strommer"]]
        samp = rng.sample(pre, min(90, len(pre)))
        ann = [{"id": c["id"], "sentences": c["sentences"]} for c in samp]
        json.dump(ann, open("fit_annotation_list.json", "w"), indent=1, ensure_ascii=False)
        print(f"preselected {len(pre)}/{len(tr)} train candidates; fit sample {len(samp)}")

    elif stage == "testpool":
        labels = json.load(open("fit_labels.json"))
        dup = set(json.load(open("fit_labels.json")).get("_duplicates", []))
        pos = {k for k, v in labels.items() if v == "True"}
        lab = {k: (k in pos) for k in labels if not k.startswith("_")}
        models = train_models(tr, lab, dup)
        pool, per = rank_top(models, te, K)
        cands_by_id = {c["id"]: c for c in te}
        ann = [{"id": i, "sentences": cands_by_id[i]["sentences"]} for i in pool]
        # randomize presentation order per the guide
        import random
        random.Random(1129).shuffle(ann)
        json.dump(ann, open("test_annotation_list.json", "w"), indent=1, ensure_ascii=False)
        json.dump(per, open("test_rankings.json", "w"), indent=1)
        print(f"union pool {len(pool)} candidates; per-system top{K}: "
              + ", ".join(f"{k}={len(v)}" for k, v in per.items()))

    elif stage == "score":
        labels = json.load(open("fit_labels.json"))
        dup = set(labels.get("_duplicates", []))
        lab = {k: (v == "True") for k, v in labels.items() if not k.startswith("_")}
        models = train_models(tr, lab, dup)
        tl = json.load(open("test_labels.json"))
        tpos = {k: v == "True" for k, v in tl.items()
                if not k.startswith("_") and v in ("True", "Borderline", "False")}
        # pool = ids present in test_labels minus duplicates
        gold = {k: v for k, v in tpos.items()}
        res = {}
        for name, (lr, sc, fs) in models.items():
            ids = list(gold)
            byid = {c["id"]: c for c in te}
            X = np.array([feat(byid[i], fs) for i in ids])
            p = lr.predict_proba(sc.transform(X))[:, 1]
            res[name] = prf(dict(zip(ids, p)), gold)
        # inter-annotator kappa from raw label files
        a = json.load(open("labels_annotatorA.json"))
        b = json.load(open("labels_annotatorB.json"))
        common = sorted(set(a) & set(b))
        res["_kappa_both_pools"] = round(kappa([a[i] for i in common], [b[i] for i in common]), 4)
        res["_n_labeled"] = len(gold)
        res["_n_positive"] = sum(1 for v in gold.values() if v)
        json.dump(res, open("holdout_scores.json", "w"), indent=1)
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
