# IR-04 video — cross-cut character identity test (2026-11-29, t_d44a4b81)

Question: can one animated character keep identity **and** expression across cuts?

## Design (frozen before generation: `params/test-protocol.json`)
- Reference: `reference/chester.png` — Quantum Oddity Chester (Character Style Match 02, 1024×1536, side-profile full body; profile-only caveat).
- Three shot briefs: S1 medium + stop-gesture surprise (hands visible), S2 close-up skeptical smirk, S3 wide night glance-back.
- Three arms, all local ComfyUI on RTX 5090 (no paid credits):
  - **A — seed-lock text-to-image** (MOSS Image SFT int8, same seed/descriptor, no reference image)
  - **B — reference img2img** (chester-ref VAE-encoded, denoise 0.65, same seed)
  - **C — first-frame conditioning across cuts** (Wan 2.2 TI2V 5B, 832×1280×49f clips per shot, still scored at frame 24; frame 0 excluded as trivially identical)
- Scoring: fixed 4-axis rubric 1–5 via single-pass VLM judge (`scores.json`, `params/rubric.json`) + whole-frame HSV histogram distance (`metrics-palette.json`).

## Results
| arm | face | costume | palette | expression | brief adherence | s/shot |
|---|---|---|---|---|---|---|
| A seed-lock t2i | 3.0 | 5.0 | 3.7 | **5.0** | scenes largely executed, framing sloppy | 30 |
| B img2img ref | 3.7 | 4.7 | 3.7 | 4.3 | **0/3 briefs** — composition locked to reference | 40 |
| C Wan TI2V | **4.7** | **5.0** | **5.0** | 4.3 | expression/gesture executed; scene/reframe resisted; 1/3 near-static | ~265 |

Key findings:
1. **Identity across cuts: yes, when each cut starts from the reference frame** (arm C, 4.9/5 identity avg, hands clean 5+5 fingers in gesture shot).
2. **Seed+text alone drifts but drifts consistently**: arm A turned Chester's brown wavy hair bright red tight curls identically in all three cuts — across-cut *coherence* without reference *fidelity*.
3. **Naive img2img reference conditioning is not a cut mechanism**: at denoise 0.65 the model re-renders the reference composition and ignores shot briefs (B).
4. First-frame conditioning resists *environment* change: none of C's clips produced the alley/night scenes; motion strength or prompt-driven scene change failed inside 2 s clips.
5. Whole-frame palette distance is confounded by background pixels (A_S1 0.87 = brick alley, not identity loss) — rubric is the primary signal; a face-region-restricted metric is a next-test item.

## Verdicts & cost
- **C (Wan 2.2 TI2V first-frame)**: best identity; ~4.5 min per 2 s cut, free (local). Use for cross-cut identity chains; expect weak scene control.
- **A (seed-lock MOSS)**: best per-shot expressiveness + scene following, 30 s, free. Identity holds costume well, face features drift.
- **B (img2img 0.65)**: not fit for multi-shot; 40 s.
- **Cloud (Runway Gen-4 reference / Act-Two)**: not exercised — Captain-approved account required; same rubric ready.
- Setup: ComfyUI desktop env was found with its torch stripped; recovered via vLLM-venv torch + PYTHONPATH shim (aimdo 0.6.0/kitchen 0.2.40/torchsde/scipy), procedure saved as skill `local-comfy-generation`. vLLM was stopped for the run and restored afterwards (`params/restore-vllm.sh`).

## Contents
- `reference/chester.png` — identity reference
- `shots/*_{A,B,C}_*` — 9 scored stills (+3 mp4 clips, +9 reference|shot VLM composites)
- `params/` — protocol, graphs, per-job history receipts, run-receipt.json, rubric
- `metrics-palette.json`, `scores.json`

Limitations: n=1 character, n=3 shots/arm, single VLM judge pass, profile-only reference, one 5090.
