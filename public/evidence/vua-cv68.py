#!/usr/bin/env python3
"""Document-grouped 5-fold cross-validation over all 68 VUA All-POS documents
(t_54370dae).

Question, and the decision rule, are fixed HERE before any fit runs.

QUESTION
    Does the paired F1 advantage of poslemma + class_weight="balanced" over the
    fixed lexical lookup persist when every document serves as held-out data
    exactly once -- document-grouped 5-fold CV over all 68 VUA All-POS documents?

PRE-REGISTERED DECISION RULE (written before the first fit; not edited after
any number was seen)
    SURVIVES iff
      (a) the pooled out-of-fold DOCUMENT-CLUSTER bootstrap 95% CI for
          (lookup - balanced) excludes 0 in balanced's favour (upper bound < 0);
      AND
      (b) balanced's out-of-fold F1 exceeds lookup's out-of-fold F1 in at
          least 4 of the 5 folds.
    DOES NOT SURVIVE if either condition fails; the report names which.
    No parameter is tuned on out-of-fold predictions. class_weight="balanced"
    (untuned, no threshold search) is the arm of record. The logit-offset arm is
    SECONDARY only and its offset is re-derived inside each training fold -- the
    previous card's +1.38 constant is never transferred.

FOLD RULE (fixed before the first fit)
    Sort the 68 distinct BNC document codes by ASCII; fold = rank mod 5.
    Deterministic, independent of label, feature or previous split membership.
    Groups are documents, never targets or fragments, so no sentence from a
    held-out document can appear in its own training set.

ARMS (identical rows, features, split and hyperparameters; only the estimator
or the comparator changes)
    lexical_lookup       fixed comparator: casefolded center token, positive iff
                         training-fold positives > training-fold negatives
    poslemma             center token + CLAWS type + casefolded lemma, C=1,
                         class_weight=None, positive iff logit > 0
    poslemma_balanced    same features, class_weight="balanced", logit > 0
    poslemma_threshold   secondary: one constant added to the logit, the
                         constant re-selected on a document-grouped inner split
                         of THIS FOLD'S TRAINING documents only

GATES (hard assertions, executed before any CV number is emitted)
    The 2026-11-23 fit/holdout split is reproduced from the same pinned inputs
    and must yield: window1 confusion TP 509 / FP 179 / TN 11,383 / FN 1,838;
    lookup F1 0.453125; plain poslemma F1 0.41859070464767617; split sizes
    57/75/58,702/8,697 fit and 11/15/13,909/2,347 holdout.

CONFIDENCE
    Pooled out-of-fold predictions are frozen first, then resampled by DOCUMENT
    (68 clusters, 2,000 draws, numpy default_rng seed 20261130, percentile
    2.5/97.5); an iid per-target bootstrap (1,000 draws) is secondary only.
    The count-based cluster resampler is asserted identical to a direct
    row-concatenating resampler on the first 25 draws.

Stdout is aggregate JSON only: fold table, pooled out-of-fold confusion
matrices, intervals, the decision-rule audit, gates, input hashes and library
versions. No corpus excerpts, token IDs or per-row predictions.

Usage: python vua-cv68.py INPUT_DIR BABY_ZIP
INPUT_DIR holds current.xml, starter.zip, train.zip; BABY_ZIP is Oxford
2553.zip. Python 3.14.9, lxml 6.0.2, scikit-learn 1.8.0, NumPy 2.5.5,
SciPy 1.18.1, threadpoolctl 3.8.0.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import runpy
import warnings

NW = runpy.run_path(str(Path(__file__).with_name('vua-neighbor-window.py')))
PREV = NW['PREV']
require = NW['require']
PINS = NW['PINS']
f1_positive = NW['f1_positive']

# ---- Pre-registered constants (fixed before the first fit) -------------------
N_FOLDS = 5
FOLD_RULE = ('sort the distinct BNC document codes by ASCII, fold = rank mod 5; '
             'groups are whole documents')
DECISION_RULE = (
    'SURVIVES iff (a) the pooled out-of-fold document-cluster bootstrap 95% CI '
    'for (lookup - balanced) excludes 0 in balanced\'s favour (upper bound < 0) '
    'AND (b) balanced out-of-fold F1 > lookup out-of-fold F1 in at least 4 of 5 '
    'folds. Does not survive if either condition fails; the failing condition is '
    'named. No parameter is tuned on out-of-fold predictions.')
CONDITION_B_MIN_FOLDS = 4
BOOT_SEED = 20261130
BOOT_DRAWS = 2000
IID_DRAWS = 1000
CLUSTER_CHECK_DRAWS = 25

# ---- Frozen 2026-11-23 / 2026-11-29 gate constants --------------------------
EXPECTED_FIT = {'documents': 57, 'fragments': 75, 'targets': 58702, 'positives': 8697}
EXPECTED_VALIDATION = {'documents': 11, 'fragments': 15, 'targets': 13909, 'positives': 2347}
EXPECTED_WINDOW1 = {'tp': 509, 'fp': 179, 'tn': 11383, 'fn': 1838}
EXPECTED_LOOKUP_F1 = 0.453125
EXPECTED_POSLEMMA_F1 = 0.41859070464767617

INNER_MODULUS = 5      # inner validation = training-fold documents with digest % 5 == 0
OFFSET_GRID = [round(-4.0 + 0.01 * i, 2) for i in range(801)]
ARMS = ('lexical_lookup', 'poslemma', 'poslemma_balanced', 'poslemma_threshold')


def fit_arm(rows, class_weight=None):
    """Fit the frozen poslemma estimator on rows; return (model, vector, features)."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    vector = DictVectorizer(sparse=True, sort=True)
    with threadpool_limits(limits=1):
        train_x = vector.fit_transform([r[5]['poslemma'] for r in rows])
        parameters = dict(NW['CTX']['MODEL'])
        parameters['class_weight'] = class_weight
        model = LogisticRegression(**parameters).fit(train_x, [r[4] for r in rows])
    return model, vector, train_x


def predict_arm(model, vector, rows):
    return tuple(map(int, model.predict(vector.transform([r[5]['poslemma'] for r in rows]))))


def lookup_predictions(train, test):
    """Fixed non-LR comparator computed inside the fold's training rows only."""
    counts = (Counter(), Counter())
    for row in train:
        counts[row[4]][next(iter(row[5]['center']))] += 1
    centers = [next(iter(r[5]['center'])) for r in test]
    return (tuple(int(counts[1][c] > counts[0][c]) for c in centers),
            tuple(c in counts[0] or c in counts[1] for c in centers))


def inner_offset(train):
    """Offset selected on a document-grouped inner split of THIS fold's train rows."""
    import numpy as np

    codes = sorted({r[0] for r in train})
    inner_docs = {c for c in codes
                  if int.from_bytes(sha256(c.encode('ascii')).digest()[:4], 'big')
                  % INNER_MODULUS == 0}
    require(4 <= len(inner_docs) <= 22, 'implausible inner validation document count')
    inner_fit = [r for r in train if r[0] not in inner_docs]
    inner_val = [r for r in train if r[0] in inner_docs]
    require(inner_fit and inner_val, 'empty inner split')
    require({r[0] for r in inner_fit}.isdisjoint(r[0] for r in inner_val),
            'inner split shares documents')

    model, vector, _ = fit_arm(inner_fit)
    gold = np.asarray([r[4] for r in inner_val])
    logits = model.decision_function(vector.transform([r[5]['poslemma'] for r in inner_val]))
    table = [f1_positive(gold, (logits + offset > 0).astype(int)) for offset in OFFSET_GRID]
    best = max(table)
    winners = [OFFSET_GRID[i] for i, value in enumerate(table) if abs(value - best) < 1e-12]
    offset = min(winners, key=lambda c: (abs(c), c))
    return offset, {'inner_documents': len(inner_docs),
                    'inner_fit_targets': len(inner_fit),
                    'inner_validation_targets': len(inner_val),
                    'selected_offset': offset,
                    'inner_validation_f1_at_selected_offset': best,
                    'inner_validation_f1_at_zero_offset': table[OFFSET_GRID.index(0.0)],
                    'tied_offsets': len(winners)}


def pair_counts(gold, pred):
    """Per-target (tp, fp, fn) indicator arrays for one arm."""
    import numpy as np

    gold_pos = gold == 1
    pred_pos = pred == 1
    return {'tp': (gold_pos & pred_pos).astype(np.int64),
            'fp': ((~gold_pos) & pred_pos).astype(np.int64),
            'fn': (gold_pos & (~pred_pos)).astype(np.int64)}


def f1_from_counts(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def cluster_bootstrap(series, gold, clusters):
    """Document-cluster percentile CIs; count-based, asserted against row resampling."""
    import numpy as np

    names = list(series)
    codes = sorted(set(clusters))
    index = np.asarray([codes.index(c) for c in clusters])
    n_clusters = len(codes)
    gold_arr = np.asarray(gold)

    # Per-cluster tp/fp/fn per arm -> exact f1 from summed counts.
    counts = {}
    for name in names:
        parts = pair_counts(gold_arr, np.asarray(series[name]))
        counts[name] = {k: np.bincount(index, weights=parts[k].astype(np.float64),
                                       minlength=n_clusters)
                        for k in ('tp', 'fp', 'fn')}

    per_cluster_rows = [np.flatnonzero(index == i) for i in range(n_clusters)]
    rng = np.random.default_rng(BOOT_SEED)
    picks = [rng.integers(n_clusters, size=n_clusters) for _ in range(BOOT_DRAWS)]

    table = np.empty((BOOT_DRAWS, len(names)))
    for draw, picked in enumerate(picks):
        for ni, name in enumerate(names):
            tp = float(counts[name]['tp'][picked].sum())
            fp = float(counts[name]['fp'][picked].sum())
            fn = float(counts[name]['fn'][picked].sum())
            table[draw, ni] = f1_from_counts(tp, fp, fn)

    # Independent cross-check: concatenate the picked rows and recount.
    for draw in range(CLUSTER_CHECK_DRAWS):
        rows = np.concatenate([per_cluster_rows[i] for i in picks[draw]])
        for ni, name in enumerate(names):
            direct = f1_positive(gold_arr[rows], np.asarray(series[name])[rows])
            require(abs(direct - table[draw, ni]) < 1e-12,
                    'count-based cluster resampler disagrees with row resampler')

    columns = {name: [round(float(v), 6) for v in np.percentile(table[:, ni], [2.5, 97.5])]
               for ni, name in enumerate(names)}
    ix = {name: ni for ni, name in enumerate(names)}
    deltas = {}
    for name in names:
        for base in ARMS:
            if name == base or name not in ix or base not in ix:
                continue
            deltas[f'{name}-{base}'] = [
                round(float(v), 6) for v in
                np.percentile(table[:, ix[name]] - table[:, ix[base]], [2.5, 97.5])]
    return {'per_arm': columns, 'delta': deltas}, table


def iid_bootstrap(series, gold):
    import numpy as np

    names = list(series)
    gold_arr = np.asarray(gold)
    preds = {name: np.asarray(series[name]) for name in names}
    table = np.empty((IID_DRAWS, len(names)))
    rng = np.random.default_rng(BOOT_SEED + 1)
    for draw in range(IID_DRAWS):
        rows = rng.integers(len(gold_arr), size=len(gold_arr))
        g = gold_arr[rows]
        for ni, name in enumerate(names):
            table[draw, ni] = f1_positive(g, preds[name][rows])
    return {name: [round(float(v), 6) for v in np.percentile(table[:, ni], [2.5, 97.5])]
            for ni, name in enumerate(names)}


def decision_audit(pooled, fold_rows, cluster_deltas):
    """Apply the pre-registered rule verbatim; no post-hoc flexibility."""
    lookup_f1 = pooled['lexical_lookup']['positive_f1']
    balanced_f1 = pooled['poslemma_balanced']['positive_f1']
    low, high = cluster_deltas['lexical_lookup-poslemma_balanced']
    lookup_minus_balanced = [low, high]
    condition_a = bool(high < 0.0)
    wins = sum(1 for f in fold_rows
               if f['poslemma_balanced']['positive_f1'] > f['lexical_lookup']['positive_f1'])
    condition_b = bool(wins >= CONDITION_B_MIN_FOLDS)
    failed = []
    if not condition_a:
        failed.append('a')
    if not condition_b:
        failed.append('b')
    return {
        'rule': DECISION_RULE,
        'lookup_pooled_f1': lookup_f1,
        'balanced_pooled_f1': balanced_f1,
        'pooled_delta_balanced_minus_lookup': round(balanced_f1 - lookup_f1, 12),
        'condition_a_ci_lookup_minus_balanced': lookup_minus_balanced,
        'condition_a_ci_excludes_zero_for_balanced': condition_a,
        'condition_b_folds_balanced_gt_lookup': wins,
        'condition_b_folds_required': CONDITION_B_MIN_FOLDS,
        'condition_b_fold_count_met': condition_b,
        'survives': bool(condition_a and condition_b),
        'failed_conditions': failed,
        'verdict': ('SURVIVES' if (condition_a and condition_b) else 'DOES_NOT_SURVIVE'),
    }


def main():
    from importlib.metadata import version

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('baby_zip', type=Path)
    args = cli.parse_args()

    fit_part, hold_part, audit, missing, multiword, checks = NW['build'](
        args.inputs, args.baby_zip)
    require(NW['split_summary'](fit_part) == EXPECTED_FIT
            and NW['split_summary'](hold_part) == EXPECTED_VALIDATION,
            'split sizes differ from the 2026-11-23 run')

    warnings.simplefilter('error', ConvergenceWarning)

    # ---------- GATE PHASE: reproduce the known constants first ---------------
    model, vector, _ = fit_arm(fit_part)
    gate_poslemma = predict_arm(model, vector, hold_part)
    gate_plain = PREV['metrics']((hold_part[i][4], gate_poslemma[i])
                                 for i in range(len(hold_part)))
    require(abs(gate_plain['positive_f1'] - EXPECTED_POSLEMMA_F1) < 1e-12,
            'plain poslemma does not reproduce the 2026-11-29 F1')
    gate_lookup, _seen = lookup_predictions(fit_part, hold_part)
    gate_lookup_metrics = PREV['metrics']((hold_part[i][4], gate_lookup[i])
                                          for i in range(len(hold_part)))
    require(abs(gate_lookup_metrics['positive_f1'] - EXPECTED_LOOKUP_F1) < 1e-12,
            'lexical comparator drifted')

    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        wvec = DictVectorizer(sparse=True, sort=True)
        wx = wvec.fit_transform([r[5]['window1'] for r in fit_part])
        wmodel = LogisticRegression(**NW['CTX']['MODEL']).fit(wx, [r[4] for r in fit_part])
        gate_window1 = tuple(map(int, wmodel.predict(
            wvec.transform([r[5]['window1'] for r in hold_part]))))
    gate_w1 = PREV['metrics']((hold_part[i][4], gate_window1[i])
                              for i in range(len(hold_part)))
    require({k: gate_w1[k] for k in ('tp', 'fp', 'tn', 'fn')} == EXPECTED_WINDOW1,
            'window1 does not reproduce the 2026-11-23 confusion counts')

    sentence_count, target_sentence_count, aligned_count = NW['CTX']['verify_alignment'](
        checks, args.inputs / 'train.zip')

    # ---------- CV PHASE ------------------------------------------------------
    rows = sorted(fit_part + hold_part, key=lambda r: (r[0], r[1], r[2], r[3]))
    require(len({r[0] for r in rows}) == 68, 'expected 68 distinct documents')
    require(len(rows) == EXPECTED_FIT['targets'] + EXPECTED_VALIDATION['targets'],
            'target total differs from the two frozen splits combined')
    codes = sorted({r[0] for r in rows})
    fold_of = {code: rank % N_FOLDS for rank, code in enumerate(codes)}

    fold_predictions = {}
    fold_rows_out = []
    fold_docs = []
    positions = {}
    for k in range(N_FOLDS):
        docs = [c for c in codes if fold_of[c] == k]
        require(docs, f'empty fold {k}')
        train = [r for r in rows if fold_of[r[0]] != k]
        test = [r for r in rows if fold_of[r[0]] == k]
        positions[k] = [i for i, r in enumerate(rows) if fold_of[r[0]] == k]
        require([rows[i] for i in positions[k]] == test, f'fold {k} position map drift')
        require({r[0] for r in train}.isdisjoint(r[0] for r in test),
                f'fold {k} shares documents with its training set')
        require(all(fold_of[c] != k for c in {r[0] for r in train}), f'fold {k} leak')

        preds = {}
        preds['lexical_lookup'], _ = lookup_predictions(train, test)
        model, vector, _ = fit_arm(train)
        preds['poslemma'] = predict_arm(model, vector, test)
        model, vector, _ = fit_arm(train, class_weight='balanced')
        preds['poslemma_balanced'] = predict_arm(model, vector, test)
        offset, offset_audit = inner_offset(train)
        model, vector, _ = fit_arm(train)
        logits = model.decision_function(
            vector.transform([r[5]['poslemma'] for r in test]))
        preds['poslemma_threshold'] = tuple(map(int, logits + offset > 0))

        for name in ARMS:
            fold_predictions.setdefault(name, {})[k] = preds[name]

        entry = {'fold': k,
                 'documents': len(docs),
                 'fragments': len({r[1] for r in test}),
                 'targets': len(test),
                 'positives': int(sum(r[4] for r in test)),
                 'training_documents': len(codes) - len(docs),
                 'training_targets': len(train),
                 'threshold_selection': offset_audit,
                 'delta_balanced_minus_lookup': round(
                     PREV['metrics']((test[i][4], preds['poslemma_balanced'][i])
                                     for i in range(len(test)))['positive_f1']
                     - PREV['metrics']((test[i][4], preds['lexical_lookup'][i])
                                       for i in range(len(test)))['positive_f1'], 12)}
        for name in ARMS:
            entry[name] = PREV['metrics']((test[i][4], preds[name][i])
                                          for i in range(len(test)))
        fold_rows_out.append(entry)
        fold_docs.append(len(docs))

    # Pool in the deterministic row order.
    pooled_series = {}
    gold = np.asarray([r[4] for r in rows])
    clusters = [r[0] for r in rows]
    for name in ARMS:
        arr = np.full(len(rows), -1, dtype=np.int64)
        for k in range(N_FOLDS):
            arr[positions[k]] = np.asarray(fold_predictions[name][k], dtype=np.int64)
        require(int(arr.min()) >= 0, f'{name} left pooled positions unfilled')
        pooled_series[name] = arr

    pooled = {name: PREV['metrics']((rows[i][4], int(pooled_series[name][i]))
                                    for i in range(len(rows))) for name in ARMS}
    # Pooled confusion totals must equal the sum of the fold confusion matrices,
    # because the fold partition is disjoint and exhaustive.
    for name in ARMS:
        for cell in ('tp', 'fp', 'tn', 'fn'):
            total = sum(f[name][cell] for f in fold_rows_out)
            require(pooled[name][cell] == total,
                    f'{name} pooled {cell} is not the fold sum (pooling misaligned)')

    boot_cluster, _table = cluster_bootstrap(pooled_series, gold, clusters)
    boot_iid = iid_bootstrap(pooled_series, gold)
    decision = decision_audit(pooled, fold_rows_out, boot_cluster['delta'])

    offsets = [f['threshold_selection']['selected_offset'] for f in fold_rows_out]
    threshold_delta = boot_cluster['delta'].get('poslemma_threshold-lexical_lookup')

    print(json.dumps({
        'dataset': 'VUA All POS official train targets only; not official test or DeepMet',
        'question': 'Does the paired F1 advantage of poslemma + class_weight="balanced" '
                    'over the fixed lexical lookup persist under document-grouped '
                    '5-fold CV across all 68 VUA All-POS documents?',
        'decision_rule_preregistered': DECISION_RULE,
        'fold_rule': FOLD_RULE,
        'folds': N_FOLDS,
        'fold_assignment': {'rule': FOLD_RULE, 'documents': len(codes),
                            'per_fold_document_counts': fold_docs,
                            'targets_total': len(rows),
                            'positives_total': int(gold.sum())},
        'arms': {
            'lexical_lookup': 'Fixed comparator: casefolded center token, positive iff '
                              'training-fold positives > training-fold negatives.',
            'poslemma': 'Center token + CLAWS type + casefolded lemma; C=1, '
                        'class_weight=None, positive iff logit > 0.',
            'poslemma_balanced': 'Same rows/features; class_weight="balanced"; positive '
                                 'iff logit > 0. Arm of record (no threshold search).',
            'poslemma_threshold': 'Secondary only: one constant added to the logit, '
                                  're-selected on a document-grouped inner split of each '
                                  'fold\'s training documents; no out-of-fold tuning.',
        },
        'common_protocol': 'Identical rows, casefolded surface tokens, '
                           'DictVectorizer(sort=True) train-only vocabulary, '
                           'LogisticRegression (lbfgs, C=1, max_iter=1000, tol=1e-6, '
                           'random_state=0), single thread, ConvergenceWarning as error; '
                           'arms differ only in estimator parameters.',
        'gates': {
            'window1_confusion': {k: gate_w1[k] for k in ('tp', 'fp', 'tn', 'fn')},
            'window1_confusion_expected': EXPECTED_WINDOW1,
            'lookup_f1_on_2026_11_23_split': gate_lookup_metrics['positive_f1'],
            'lookup_f1_expected': EXPECTED_LOOKUP_F1,
            'poslemma_f1_on_2026_11_23_split': gate_plain['positive_f1'],
            'poslemma_f1_expected': EXPECTED_POSLEMMA_F1,
            'fit_split': NW['split_summary'](fit_part),
            'holdout_split': NW['split_summary'](hold_part),
            'split_sizes_match_2026_11_23': True,
            'gate_phase_completed_before_cv': True,
        },
        'alignment': {**audit, 'ets_training_sentence_rows': sentence_count,
                      'target_bearing_sentences': target_sentence_count,
                      'aligned_targets': aligned_count,
                      'marker_stripped_reference_parity': True,
                      'training_marker_gold_disagreements': 0,
                      'annotated_pass': {'multiword_token_elements': multiword,
                                         'attribute_counts_over_all_training_tokens':
                                             dict(missing),
                                         'surface_parity_with_neutral_map': True},
                      'note': 'Alignment unchanged from the 2026-11-29 run; re-verified here.'},
        'fold_table': fold_rows_out,
        'pooled_out_of_fold': {'targets': len(rows), 'positives': int(gold.sum()),
                               **pooled},
        'bootstrap': {
            'seed': BOOT_SEED, 'draws': BOOT_DRAWS,
            'unit': 'document (68 clusters), percentile 2.5/97.5',
            'note': 'Pooled out-of-fold predictions frozen before resampling; '
                    'count-based cluster resampler asserted identical to a direct '
                    'row-concatenating resampler on the first 25 draws.',
            'iid_per_target_secondary_draws': IID_DRAWS,
            'cluster': boot_cluster,
            'iid': boot_iid,
        },
        'threshold_arm_secondary': {
            'offsets_per_fold': offsets,
            'offset_spread': {'min': min(offsets), 'max': max(offsets)},
            'previous_card_constant_not_transferred': True,
            'delta_threshold_minus_lookup_cluster_ci': threshold_delta,
            'note': 'Secondary row only; not part of the pre-registered decision.',
        },
        'decision': decision,
        'selection_discipline': {
            'holdout_used_for_selection': False,
            'parameter_tuned_on_out_of_fold_predictions': False,
            'tuned_quantities': ['threshold_arm_secondary offset only, re-selected per '
                                 'fold on a document-grouped inner split of that fold\'s '
                                 'training documents'],
            'arm_of_record': 'poslemma_balanced (untuned, picks no threshold)',
        },
        'versions': {p: version(p) for p in
                     ('lxml', 'scikit-learn', 'numpy', 'scipy', 'threadpoolctl')},
        'input_sha256': PINS,
    }, indent=2))


if __name__ == '__main__':
    main()