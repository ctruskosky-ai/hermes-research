# IR-06 hosting — can the 28 MiB asset be served under Cloudflare's 25 MiB file ceiling?

Task `t_79f75b9f`, run 2026-12-01. Interest List 12.1/12.2, Research Issue IR-06.
Section on the site: `Website/hosting.html#asset-ceiling`.

**Question.** The pinned heavy workload carries one 28 MiB asset — 29,360,128 B — against
Cloudflare Pages' 25 MiB per-file ceiling, 26,214,400 B. Every other Cloudflare row for that
workload is measured and clear. Can locally installed encoders produce a **servable file
≤ 26,214,400 B** at a pre-registered **SSIM ≥ 0.98**, and if so what single deploy rule
(long side + codec + quality) follows, and does it change the published Cloudflare row?

**Answer: `ENCODE_BELOW_CEILING`.** 45 pre-registered points, all under the ceiling, six above
the floor. The largest long side that clears both is **3,000 px JPEG XL at Butteraugli
distance 0.5 — 1,028,271 B, 3.92% of the ceiling, SSIM 0.9836**, reproduced byte for byte
(sha256 `8f5bec1bcccd9fbd…`). On this asset the byte ceiling never binds; the quality floor does.

## Files

| File | What it is |
|---|---|
| `fetch_asset.py` | Fetches the source photograph and records provenance (URL, HTTP status, bytes, sha256, Commons API metadata, licence). Run once. |
| `asset-provenance.json` | Output of the fetch: the asset's identity and licence, so the ladder can be rebuilt from the same bytes. |
| `encode_ladder.py` | The harness. Pre-registration in the docstring and written into `results.json` before the first encode; runs the gates, builds five rung references, encodes 45 points, scores SSIM, re-derives the verdict, re-encodes the judged point for determinism. Resumable via `ladder-progress.jsonl`. |
| `results.json` | Pre-registration, gates, asset, rung references, all 45 rows, determinism, verdict and deploy rule. |
| `ladder-progress.jsonl` | One line per completed point, so a re-run skips finished work instead of repeating it. |
| `make_section_html.py` | Renders `#asset-ceiling` from `results.json` and inserts or replaces it in `hosting.html`. Every number in the prose is interpolated from the JSON. |
| `section.html` | The rendered section, for diffing against the page. |
| `recheck_numbers.py` | Stdlib only. Re-derives every published cell from `results.json`, the files on disk and the page: bytes, percentages, sha256, SSIM to 4 dp, the floor test, the verdict code, the deploy rule, the 45 page table rows, the headline strings and the amended heavy-workload row. **946 checks, 0 errors, exit 0.** |

## Where the artefacts live

The 28 MiB source and the 45 encodes are **not** in the site tree — they would add roughly
70 MB of images to the repository. They live under
`Enterprise/Hermes/Runs/ir06-28mib-2026-12-01/`:

```
asset/source.jpg              54,326,024 B   7,952×5,304   sha256 abd5403354f2a3c6…
refs/ref-6000.png             38,044,996 B
refs/ref-4000.png             15,562,770 B
refs/ref-3000.png              8,609,765 B
refs/ref-2400.png              5,464,438 B
refs/ref-1600.png              2,443,617 B
enc/<rung>-<codec>-<param>.{webp,jxl,jpg}    45 files, 147,872 – 3,637,119 B
```

`recheck_numbers.py` reports an error, rather than skipping a row, if those files are gone:
a row whose file has disappeared can no longer be checked.

To rebuild from nothing:

```sh
cd Enterprise/Hermes/Interests/Website/evidence/ir06-28mib-2026-12-01
python3 fetch_asset.py          # re-fetch the source, rewrite asset-provenance.json
python3 encode_ladder.py        # gates, references, 45 encodes, results.json
python3 make_section_html.py    # regenerate #asset-ceiling in hosting.html
python3 recheck_numbers.py      # expect: 946 checks, 0 errors, exit 0
```

## Method, in one paragraph each

**Reference.** Each rung has its own reference: the source scaled to that long side with
Lanczos (`scale=W:-2:flags=lanczos`), stored losslessly as PNG. Encodes are made from that PNG
and scored against it, so a 3,000 px encode is never compared with the 7,952 px original —
that would score resolution loss, not codec loss.

**Metric.** ffmpeg's `ssim` filter over the full frame, both inputs converted to `rgb24` so the
full-range MJPEG path and the limited-range paths meet in one colour space. The published
number is the filter's `All` value, the mean of the R, G and B planes, to four decimals. It is
stricter than a luma-weighted score for the chroma-subsampled codecs.

**Ladder, fixed before measurement.** Long sides 6,000 / 4,000 / 3,000 / 2,400 / 1,600 px;
WebP `-quality` 80/90/95 with `compression_level 6`; JPEG XL `-distance` 2.0/1.0/0.5 (ffmpeg's
`libjxl` wrapper has no `-quality` option, so the three quality levels are realised at the
Butteraugli distances libjxl's documentation equates with them, and every row records the
parameter actually passed); MJPEG `-q:v` 2/4/6. All 45 points are published.

**Gates, all passed before the first scored point.** `libwebp`, `libjxl`, `mjpeg` and the
`ssim` filter present on ffmpeg n9.0.1 at `~/.hermes/tools/ffmpeg-9.0.1-linux-x64/bin/ffmpeg`;
source hashed (54,326,024 B, 1.85× the workload asset, so no upscaling and no added detail);
harness validated on a known pair — identical inputs **1.0000**, `gblur=sigma=3` **0.8738**;
judged point re-encoded and byte-identical.

## Results

Every point is under the ceiling. Best point per rung:

| Long side | Best SSIM | Codec / setting | Bytes | % of ceiling |
|---|---|---|---|---|
| 6,000 px | 0.9665 | JPEG XL distance 0.5 | 3,637,119 | 13.87% |
| 4,000 px | 0.9796 | JPEG XL distance 0.5 | 1,721,247 | 6.57% |
| 3,000 px | **0.9836** | JPEG XL distance 0.5 | 1,028,271 | 3.92% |
| 2,400 px | 0.9856 | JPEG XL distance 0.5 | 696,402 | 2.66% |
| 1,600 px | 0.9876 | JPEG XL distance 0.5 | 362,624 | 1.38% |

The six points that clear SSIM 0.98: 3,000 px JXL d0.5 (0.9836); 2,400 px JXL d1.0 (0.9811) and
d0.5 (0.9856); 1,600 px WebP q95 (0.9801), JXL d1.0 (0.9820) and d0.5 (0.9876). SSIM rises as
the rung falls because each rung is scored against its own reference.

**Deploy rule.** Serve at a 3,000 px long side (3,000×2,002), JPEG XL, distance 0.5, effort 7:

```sh
ffmpeg -i source.jpg -vf scale=3000:-2:flags=lanczos -frames:v 1 ref-3000.png
ffmpeg -i ref-3000.png -c:v libjxl -distance 0.5 -effort 7 -pix_fmt rgb24 -frames:v 1 asset-3000.jxl
```

1,028,271 B, 3.92% of the ceiling, SSIM 0.9836. Widest-support alternative that also passes:
1,600 px WebP q95, 356,070 B, 1.36%, SSIM 0.9801 — measured, but 1,400 px lower.

## Limits

- One photograph, not the workload's actual file (which is not available here). Compressibility
  is a property of the image, so another frame could fail where this one passes.
- The ladder's quality grid is coarse. The 4,000 px best point misses the floor by 0.0004 at
  6.57% of the ceiling, so a higher-quality 4,000 px point would probably pass — unmeasured, so
  not claimed.
- SSIM is a structural score, not a perceptual verdict. No human judged the outputs. The judged
  file was decoded and inspected once at full frame, and showed no blocking, banding or smearing,
  but that is a spot check, not a study.
- File size is measured; browser decoding of JPEG XL is not. That is why the WebP alternative
  is published beside the rule.
- Nothing was deployed. The 25 MiB ceiling came from Cloudflare's documentation
  (`hosting.html#sS1`) and was applied to files on disk.
- One encoder build. A different libwebp or libjxl version will produce different bytes at the
  same nominal quality.

## QA

- `python3 recheck_numbers.py` → **946 checks, 0 errors, exit 0**.
- Negative control (`~/.hermes/cache/scratch/negative_control.py`): five deliberate mutations of
  the page — bytes cell, SSIM cell, percentage cell, floor cell, `h2` title, and a deleted table
  row — each caught, each exiting 1.
- `python3 Website/evidence/validate-site-20261130.py` → exit 0. Site: 11 pages, 409 ids, no
  duplicate ids, 0 unresolved fragments, 0 missing local targets, tags balanced. `hosting.html`:
  86 ids (86 unique), 192 fragment refs to 37 distinct targets, 0 unresolved, 14 local hrefs
  (0 missing), 31 external hrefs, 31 source entries ↔ 164 markers, no entry without a citation
  and no citation without an entry, 121,034 B.
