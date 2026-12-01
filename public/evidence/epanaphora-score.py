"""Paper-faithful Table 8 scoring on the constructed holdout.

For each system S with own top-K pool cutoff:
  true_positives_S = |topK_S ∩ both-True labels|
  S_positives      = both-True candidates the system ranked in its top K (coverage)
  total_positives  = 29 (union gold)
  precision        = true_positives / K
  recall           = true_positives / S_positives   (paper §3.4.2, relative to
                     own pool; NOT comparable across different pool sizes)
  F                = harmonic mean
  P@K              = true_positives / K  (paper note: equals precision here)
  AP@K             = mean of precision-at-r over positives within top K
"""
import json

K = 45
tl = json.load(open("test_labels.json"))
gold = {k: v == "True" for k, v in tl.items() if v != "Duplicate"}
total_pos = sum(gold.values())
rankings = json.load(open("test_rankings.json"))

out = {"total_positives_union": total_pos, "pool_size": len(gold), "K": K}
out = dict(out)  # copy so value types stay mixed
for name, top in rankings.items():
    top_ids = [i for i, p in sorted(top, key=lambda x: -x[1])]
    ranked = top_ids[:K]
    tp = sum(1 for i in ranked if gold.get(i, False))  # duplicates = fp slots
    # paper §4.3.2: recall denominator = positives in the annotated UNION pool
    prec = tp / K
    rec = tp / total_pos if total_pos else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    hits = 0
    aps = []
    for r, i in enumerate(ranked, 1):
        if gold.get(i, False):
            hits += 1
            aps.append(hits / r)
    ap = sum(aps) / total_pos if total_pos else 0.0
    out[name] = {"true_positives_in_topK": tp, "positives_in_union": total_pos,
                 "precision": round(prec, 4), "recall_union": round(rec, 4),
                 "F": round(f1, 4), "P@K": round(prec, 4), "AP@K": round(ap, 4)}
json.dump(out, open("holdout_scores_table8.json", "w"), indent=1)
print(json.dumps(out, indent=1))
