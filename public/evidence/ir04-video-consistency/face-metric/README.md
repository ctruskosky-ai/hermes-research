# IR-04 video — face-region identity metric (2026-11-29, t_7940bfa6)

One falsifiable question: does a **head-region-restricted identity distance** against
`../reference/chester.png` rank the nine already-scored stills in the same order as the VLM rubric
face scores (C 4.7 > B 3.7 > A 3.0), and does it stop flagging arm A's brick-alley shot `A_S1`
(whole-frame distance 0.87) as an identity failure?

No image generation, no GPU work: this is a measurement pass over the nine stills the earlier test
(`t_d44a4b81`) produced and the VLM scored, using the C arm's scored frame 24 as before.

## Answer

**The face-region metric passes both pre-registered conditions and is adopted — but the
diagnostics show the correlation is carried by the brightness/saturation channels, so it is a
head-region palette statistic, not a face-embedding identity metric. It also does not rescue
`A_S1`.**

| arm | rubric face score | mean whole-frame HSV | mean head-crop HSV | mean head-crop SSIM |
|---|---|---|---|---|
| A seed-lock t2i | 3.0 | 0.4787 | **0.5605** | 0.4351 |
| B img2img ref | 3.7 | 0.1102 | **0.3401** | 0.3805 |
| C Wan first-frame | 4.7 | 0.1197 | **0.1992** | 0.3793 |

Head-crop HSV orders **C < B < A** (condition 2 ✓). Spearman ρ against the per-shot rubric face
score over the nine shots:

| metric | ρ vs face score | exhaustive 9! rank-permutation p, two-sided |
|---|---|---|
| whole-frame HSV (baseline) | −0.2907 | 0.445 |
| head-crop HSV | **−0.7661** | **0.022** |
| head-crop SSIM | −0.4633 | 0.206 |

Gain over the whole-frame baseline = **−0.4754**, past the −0.3 threshold (condition 1 ✓). The
decision rule, fixed in `protocol.json` before any distance was computed, therefore adopts the
head-crop HSV distance.

What the crop actually fixes is visible in the rankings. Whole-frame farthest-first is
`A_S1, A_S2, A_S3, C_S1, C_S3, B_S3, C_S2, B_S2, B_S1` — C and B interleave, and C's best-identity shot
`C_S1` scores *worse* than every B shot. Head-crop farthest-first is `A_S1, A_S2, A_S3, B_S3, B_S2,
B_S1, C_S1, C_S2, C_S3` — three clean, non-overlapping arm blocks: A 0.456–0.679, B 0.313–0.384,
C 0.192–0.210.

`A_S1` is the honest exception to "the crop de-confounds": its distance drops 0.8692 → 0.6791
(−0.19, the largest drop of any shot, so the brick alley was indeed most of the penalty), but it stays
the **farthest of all nine shots** under the crop too, and still exceeds every B and C shot. Arm A's
face really did drift away from the reference (brown→red hair, tighter curls, in all three cuts); the
crop removes the background confound without awarding credit for a likeness that isn't there.

SSIM is directionally consistent (C < B < A, ρ −0.46) but not significant at n=9 and does not clear
the 0.3 gain threshold against the HSV baseline — reported for completeness, not adopted.

## What the adopted metric is actually responding to (post-hoc diagnostics)

The pre-registered test says _adopt_; it does not say _identity_. `_diagnostics_posthoc.py` asks the
follow-up question on the same frozen crops, and the answer materially qualifies the result
(`diagnostics-posthoc.json`):

| variant (same frozen crops unless stated) | ρ vs face score | arm order C<B<A |
|---|---|---|
| full HSV (pre-registered) | −0.7661 | ✓ |
| **value channel alone** | **−0.7661** | ✓ |
| saturation channel alone | −0.7216 | ✓ |
| hue channel alone | −0.1069 | ✗ (A 0.145 > C 0.013 ≈ B 0.013) |
| hair stripped (top 40 % of box dropped) | −0.6414 | ✓ |
| box dilated 10 % | −0.7661 | ✓ |
| box eroded 10 % | −0.7661 | ✓ |

Two things follow. First, **the brightness channel alone reproduces the entire adopted correlation
exactly** (ρ −0.7661, identical arm means ordering). Hue — the channel that would carry "red hair vs
brown hair" as a hue shift — is almost flat and does not order the arms at all; brown and red hair
here differ mainly in value and saturation, not in hue. So the distance separates the arms on **how
dark and how saturated the head region is**, which conflates genuine hair-colour drift with the
scene lighting that arm A's night shots carry inside the crop (`A_S1` value distance 0.487,
`A_S2` 0.225, versus `A_S3` 0.055 and every B/C shot 0.024–0.069). Second, the result is **not
knife-edge on the hand-set boxes**: ±10 % box jitter leaves ρ and the arm ordering unchanged, and
stripping the hair still orders the arms with a −0.35 gain. The ordering is a property of the
images, not of one lucky crop.

The honest reading is therefore narrower than "the confound was the frame, not the face". Restricting
to the head **removes the background-area confound** (the arms stop interleaving, and `A_S1` loses
most of its 0.87), but what remains inside the box is still a colour/luminance statistic. On this
evidence the metric is a good **shot-level palette-consistency check for a cut**, and it is not a
face-identity metric; the VLM rubric remains the identity authority, and the SSIM term — the closest
thing here to structure — is the one that fails the 0.3 gain test. A structural metric (face
embedding, or SSIM on a pose-normalised, lighting-normalised crop) is the real next test.

## Per-shot distances

| shot | rubric face | whole-frame HSV | head-crop HSV | head-crop SSIM | crop px |
|---|---|---|---|---|---|
| A_S1 | 3 | 0.8692 | 0.6791 | 0.4747 | 266×277 |
| A_S2 | 3 | 0.4297 | 0.5469 | 0.4558 | 512×717 |
| A_S3 | 3 | 0.1371 | 0.4555 | 0.3747 | 235×256 |
| B_S1 | 3 | 0.1089 | 0.3128 | 0.3828 | 287×346 |
| B_S2 | 4 | 0.1094 | 0.3230 | 0.3714 | 287×361 |
| B_S3 | 4 | 0.1123 | 0.3844 | 0.3872 | 287×346 |
| C_S1 | 5 | 0.1351 | 0.2096 | 0.4128 | 241×346 |
| C_S2 | 4 | 0.1118 | 0.1959 | 0.3652 | 241×352 |
| C_S3 | 5 | 0.1123 | 0.1921 | 0.3599 | 241×339 |

Whole-frame values reproduce `../metrics-palette.json` exactly (all nine `reproduces_published: true`;
the module import rewrote that file and the nine `_pair.jpg` composites byte-identically — hashes
verified, `import_side_effects.changed_by_import = []`).

## Method (frozen in `protocol.json`)

- **Distance function reused, not forked.** `../metrics.py` is imported unchanged; both the whole-frame
  and head-crop HSV distances call its `hsv_hist` (8×8×6 bins, 256×256 resize, normalized) and
  `hist_distance` (1 − histogram intersection).
- **Head boxes are hand-set** fractions of each source image, recorded in `protocol.json` *before*
  measurement and applied unchanged. They were seeded from a background-subtracted foreground mask
  (border-ring median colour, RGB distance > 40, 5×5 open / 9×9 close, `cv2.connectedComponentsWithStats`)
  which isolates the hair mass but not skin, then extended outward/downward and verified by rendering
  every crop and inspecting it (candidate sets v0→v3, then the frozen v4 set: v4 differs from v3 only
  in the B_S1/B_S3 lower edge, y1 0.210→0.240). No distance was computed during any of those passes
  (v4 and `protocol.json` were written 14:11:07; the first crops 14:11:29); nothing was re-tuned
  afterwards. Box placement was not blind — the operator knew which arm each image belonged to and
  knew the published rubric scores. See `_boxes_v0…v4.json` for the candidate sets, and
  `_boxcheck/measured_crops_sheet.png` for the crops that were actually measured.
- **SSIM term** is local to `measure.py` (no skimage/scipy in the PIL+numpy interpreter): grayscale,
  resize 128×128 bilinear, non-overlapping 8×8 windows, K1=0.01, K2=0.03, L=1.0, distance
  `(1 − mean SSIM)/2` so 0 = identical.
- **Correlation**: Spearman with mean ranks for ties, implemented directly (no scipy), sign
  convention fixed as "distance negatively correlated with score"; p-value is an exhaustive
  permutation over all 9! relabellings. The permutation permutes the **ranks** of the score vector,
  so the null is the null of the statistic actually reported. (A first pass permuted raw values —
  a Pearson null — and reported p 0.017; that p was wrong for ρ and has been corrected to 0.022.
  `protocol.json` is left as frozen; this note records the correction.)
- **Decision rule** (fixed before measuring): adopt if ρ(face-crop) ≤ ρ(whole-frame) − 0.3 **and** mean
  face-crop distance orders C < B < A. Either failure ⇒ reject and report.

## Reproduce

```
cd Website/evidence/ir04-video-consistency/face-metric
/home/charles/venvs/unsloth-nvfp4/bin/python measure.py              # numpy 2.4.6, Pillow 13.0.0, cv2 5.1.0, Python 3.13.17
/home/charles/venvs/unsloth-nvfp4/bin/python _verify_independent.py  # re-derives distances and rho without importing measure.py
/home/charles/venvs/unsloth-nvfp4/bin/python _diagnostics_posthoc.py # channel decomposition, hair-strip, box jitter
```

Writes `results.json` (per-shot distances, arm means, Spearman + permutation p, decision, crop pixel
boxes, import side-effect hashes) and the nine head crops under `_crops/`. `_boxcheck/` holds the crop
sheets used to place the boxes; `_grids/` the 10 %-grid montages used to read them; scratch probe
scripts are prefixed `_`.

## Limits

- **n=1 character, 3 shots per arm, 9 points.** Spearman on nine points is coarse; the rank-permutation
  p (0.022) is the honest uncertainty statement and the metric ordering is one run.
- **Crop boxes are a hand-set parameter, not a detector.** A different box placement could move the
  numbers; boxes are published here precisely so this can be re-run. `A_S2`'s hair is cropped by the
  source frame itself (its box starts at y=0), so that shot's crop is slightly tighter than the others'.
- **Single reference, and it is a side profile.** The reference head is a profile view while `C_S1` is
  frontal, so the HSV/SSIM terms partly measure pose mismatch, not identity. A frontal/three-quarter
  companion reference is the next control.
- **Colour-histogram identity is coarse, and the diagnostics show what that costs.** The adopted
  distance's correlation is fully reproduced by the value channel alone (ρ −0.766), while hue alone
  gives −0.107 and does not order the arms. It therefore responds to darkness/saturation — hair
  colour drift *and* the scene lighting arm A carries inside the crop — and not to facial structure.
  It is a head-region palette statistic. Box jitter (±10 %) and hair-stripping do not overturn the
  ordering, so the finding is stable; the interpretation is what is limited.
- Rubric face scores are single-pass VLM judgements, so ρ is correlation against a noisy judge — and
  if that judge is itself sensitive to head-region brightness, metric and rubric can agree without
  either measuring identity. Nothing here separates those two explanations.

## Files

- `protocol.json` — frozen crop boxes, metric definitions, correlation and decision rule
- `measure.py` — measurement script (imports `../metrics.py`)
- `results.json` — machine-readable results
- `_diagnostics_posthoc.py`, `diagnostics-posthoc.json` — post-hoc channel decomposition,
  hair-stripped and box-jitter variants (qualify the interpretation; do not alter the verdict)
- `_verify_independent.py` — re-derives every distance and ρ without importing `measure.py`
- `_crops/` — the nine head crops actually measured (+ `REF.png`)
- `_boxcheck/` — crop verification sheets, including `measured_crops_sheet.png` rendered from the
  crops that were actually measured (the older sheet shows an earlier candidate box set)
- `_grids/` — grid montages used to place the boxes