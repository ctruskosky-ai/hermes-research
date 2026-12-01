#!/usr/bin/env python3
"""IR-04 structural metric — INDEPENDENT stdlib-only recheck (kanban t_57c8dc0f).

Rebuilds every published cell of structural-results.json WITHOUT numpy, Pillow or any
import from structural.py: ranks and Spearman from the published per-shot values, the
exhaustive 9! permutation p by brute-force enumeration in pure Python, arm means, the box
jitter correlations, the two thresholds, the luminance-control choice and the verdict
string. Any disagreement exits non-zero.

Run: /usr/bin/python3 _recheck_structural.py
"""
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = json.load(open(HERE / "structural-results.json"))
LABELS = list(D["per_shot"])
SCORES = [D["per_shot"][l]["face_score"] for l in LABELS]
fail = []


def check(name, got, want, tol=5e-4):
    ok = (abs(float(got) - float(want)) <= tol) if not isinstance(want, (str, bool)) else got == want
    if not ok:
        fail.append(f"{name}: rebuilt {got!r} != published {want!r}")
    return ok


def mean_rank(x):
    idx = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    for pos, i in enumerate(idx):
        r[i] = pos + 1
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[idx[j + 1]] == x[idx[i]]:
            j += 1
        if j > i:
            m = sum(range(i + 1, j + 2)) / (j - i + 1)
            for k in range(i, j + 1):
                r[idx[k]] = m
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    a = [v - ma for v in a]
    b = [v - mb for v in b]
    num = sum(x * y for x, y in zip(a, b))
    den = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
    return num / den if den else 0.0


def spearman(a, b):
    return pearson(mean_rank(a), mean_rank(b))


def arm_means(series):
    out = {}
    for arm in "ABC":
        vals = [series[i] for i, l in enumerate(LABELS) if l[0] == arm]
        out[arm] = round(sum(vals) / len(vals), 6)
    return out


S_RANKS = mean_rank(SCORES)
S_C = [v - sum(S_RANKS) / 9 for v in S_RANKS]
S_N = sum(v * v for v in S_C) ** 0.5
S_UNIT = [v / S_N for v in S_C]
PERMS = list(itertools.permutations(range(9)))


def perm_p(series):
    d = mean_rank(series)
    dc = [v - sum(d) / 9 for v in d]
    dn = sum(v * v for v in dc) ** 0.5
    d_unit = [v / dn for v in dc]
    obs = sum(x * y for x, y in zip(d_unit, S_UNIT))
    hits = 0
    for p in PERMS:
        rho = sum(d_unit[i] * S_UNIT[p[i]] for i in range(9))
        if abs(rho) >= abs(obs) - 1e-12:
            hits += 1
    return obs, hits / len(PERMS)


if len(PERMS) != 362880:
    fail.append(f"permutation count {len(PERMS)} != 362880")

# --- 1. per-shot table: rebuild rho + p for primary, secondary, both luminance controls ---
series = {
    "d_mssim": [D["per_shot"][l]["d_mssim"] for l in LABELS],
    "d_hog": [D["per_shot"][l]["d_hog"] for l in LABELS],
    "d_lum_meanstd": [D["per_shot"][l]["d_lum_meanstd"] for l in LABELS],
    "d_val_hist": D["luminance_controls"]["value_channel_hist"]["values"],
}
published = {
    "d_mssim": D["primary_mssim"], "d_hog": D["secondary_hog"],
    "d_lum_meanstd": D["luminance_controls"]["masked_meanstd"],
    "d_val_hist": D["luminance_controls"]["value_channel_hist"],
}
rebuilt = {}
for k, v in series.items():
    obs, p = perm_p(v)
    rebuilt[k] = {"rho": obs, "p": p}
    check(f"{k}.rho", obs, published[k]["spearman"]["observed_rho"], 1e-5)
    check(f"{k}.p", p, published[k]["spearman"]["perm_p_two_sided"], 1e-6)
    check(f"{k}.permutations", len(PERMS), published[k]["spearman"]["permutations"])
    for arm, mv in arm_means(v).items():
        check(f"{k}.arm_mean.{arm}", mv, published[k]["arm_means"][arm], 1e-6)
    # arm ordering reconstructed from the arm means
    order = sorted("ABC", key=lambda a: arm_means(v)[a])
    check(f"{k}.arm_order", order == ["C", "B", "A"], published[k]["arm_order_C_lt_B_lt_A"])

# --- 2. rank vectors and the claim that mssim orders exactly like the value channel -----
r_m = mean_rank(series["d_mssim"])
r_v = mean_rank(series["d_val_hist"])
check("mssim_rho_eq_val_rho", abs(rebuilt["d_mssim"]["rho"] - rebuilt["d_val_hist"]["rho"]) < 1e-6, True)
rank_notes = {l: int(r) for l, r in zip(LABELS, r_m)}
val_rank_notes = {l: int(r) for l, r in zip(LABELS, r_v)}

# --- 3. thresholds, luminance-control choice, verdict derivation ------------------------
dec = D["decision"]
rho_m = rebuilt["d_mssim"]["rho"]
rho_lum = max(abs(rebuilt["d_lum_meanstd"]["rho"]), abs(rebuilt["d_val_hist"]["rho"]))
check("rho_luminance_control_used", rho_lum, dec["rho_luminance_control_used"], 1e-6)
i = abs(rho_m) >= 0.5
ii = (abs(rho_m) - rho_lum) >= 0.3
check("condition_i", i, dec["condition_i_passed"])
check("condition_ii", ii, dec["condition_ii_passed"])
check("gain", abs(rho_m) - rho_lum, dec["abs_rho_gain_over_luminance"], 1e-6)
expected = "SUPPORTED" if (i and ii) else "CONFOUNDED" if i else "NOT_SUPPORTED"
check("verdict", expected, dec["verdict"])

# --- 4. box-jitter correlations rebuilt from their own published per-shot values --------
jit_rebuilt = {}
for tag, v in D["box_jitter"].items():
    vals = v["d_mssim"]["values"]
    obs, p = perm_p(vals)
    jit_rebuilt[tag] = {"rho": obs, "p": p}
    check(f"jitter.{tag}.rho", obs, v["d_mssim"]["spearman"]["observed_rho"], 1e-5)
    check(f"jitter.{tag}.p", p, v["d_mssim"]["spearman"]["perm_p_two_sided"], 1e-6)
    check(f"jitter.{tag}.verdict", v["decision"]["verdict"], expected)
    for arm, mv in arm_means(vals).items():
        check(f"jitter.{tag}.arm_mean.{arm}", mv, v["d_mssim"]["arm_means"][arm], 1e-6)

# --- 5. post-hoc sensitivity block ------------------------------------------------------
ph = D["post_hoc_sensitivity_fixed_windows"]
obs_ph, p_ph = perm_p(ph["values"])
check("posthoc.rho", obs_ph, ph["spearman"], 1e-5)
check("posthoc.p", p_ph, ph["perm_p"], 1e-6)

# --- 6. integrity flags ----------------------------------------------------------------
check("inputs_unchanged", D["inputs_unchanged"], True)
check("crop_boxes_reproduce", all(v["identical"] for v in D["crop_box_reproduction"].values()), True)
check("scores_sha_recorded", "scores.json" in D["inputs_sha256"], True)

print(json.dumps({
    "labels": LABELS, "scores": SCORES,
    "rebuilt_rho": {k: round(v["rho"], 6) for k, v in rebuilt.items()},
    "rebuilt_p": {k: round(v["p"], 6) for k, v in rebuilt.items()},
    "mssim_rank_of_distance": rank_notes,
    "val_rank_of_distance": val_rank_notes,
    "ranks_differ_at": [l for l in LABELS if rank_notes[l] != val_rank_notes[l]],
    "jitter": {k: {"rho": round(v["rho"], 6), "p": round(v["p"], 6)} for k, v in jit_rebuilt.items()},
    "verdict_rebuilt": expected,
    "checks_failed": fail,
    "checks_run": 4 * 4 + 4 + 6 + 2 * 6 + 3 + 3,
}, indent=1))
sys.exit(1 if fail else 0)