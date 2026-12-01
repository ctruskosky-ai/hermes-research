#!/usr/bin/env python3
"""Estimator-vs-feature test for the poslemma shortfall (t_0ca00111).

Question, fixed before scoring: on the pinned VUA All-POS document holdout, does
the poslemma logistic model (F1 0.41859070464767617, 2026-11-29 neighbour-window
run) reach or beat the fixed lexical lookup (F1 0.453125) once the estimator's
class prior / decision threshold is adjusted, or does the -0.035 gap persist?

Arms (identical rows, split, features where stated):
    poslemma            center token + CLAWS type + casefolded lemma, C=1, logit>0
    poslemma_balanced   same features, class_weight='balanced'
    poslemma_threshold  same features, one constant logit offset selected on a
                        DOCUMENT-GROUPED INNER SPLIT OF THE FIT SET ONLY, then
                        applied unchanged to the holdout (no holdout tuning)
    poslemma_window1    union of poslemma and +-1 window unigrams, C=1, logit>0
    lexical_lookup      fixed non-LR comparator (train positives > negatives)

Decision rule (card):
    gap closes  if best adjusted arm point F1 >= 0.453125, or its cluster
                bootstrap CI for (lookup - arm) includes 0;
    feature gap if best arm F1 is >= 0.02 below lookup with a CI excluding 0.

Protocol: reuse of the 2026-11-29 neighbour-window runner via runpy (parsing,
SHA-256 document split, feature construction, gate constants). Hard gates before
any new score: window1 confusion 509/179/11383/1838, lookup F1 0.453125, split
sizes 57/75/58702/8697 fit and 11/15/13909/2347 holdout, poslemma plain F1 exact;
plus reproduction of the stored 2026-11-29 cluster bootstrap intervals for
lookup and poslemma with the same seed/draws/row order.

Confidence: document-cluster bootstrap (11 holdout documents, 2,000 draws,
numpy default_rng seed 20261129, percentile 2.5/97.5) over frozen per-target
predictions; iid per-target bootstrap secondary. Stdout is aggregate JSON only:
no corpus excerpts, token IDs or per-row data.

Usage: python vua-estimator-gap.py INPUT_DIR BABY_ZIP
INPUT_DIR holds current.xml, starter.zip, train.zip; BABY_ZIP is Oxford 2553.zip.
Python 3.14.9, lxml 6.0.2, scikit-learn 1.8.0, NumPy 2.5.5, SciPy 1.18.1,
threadpoolctl 3.8.0.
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
BOOT_SEED = NW['BOOT_SEED']
BOOT_DRAWS = NW['BOOT_DRAWS']
f1_positive = NW['f1_positive']
# Frozen 2026-11-23 / 2026-11-29 constants re-asserted here.
EXPECTED_FIT = {'documents': 57, 'fragments': 75, 'targets': 58702, 'positives': 8697}
EXPECTED_VALIDATION = {'documents': 11, 'fragments': 15, 'targets': 13909, 'positives': 2347}
EXPECTED_WINDOW1 = {'tp': 509, 'fp': 179, 'tn': 11383, 'fn': 1838}
EXPECTED_LOOKUP_F1 = 0.453125
EXPECTED_POSLEMMA_F1 = 0.41859070464767617
EXPECTED_LOOKUP_CI = [0.404823, 0.503679]
EXPECTED_POSLEMMA_CI = [0.377773, 0.478049]
ARMS = ('poslemma', 'poslemma_balanced', 'poslemma_threshold', 'poslemma_window1')
INNER_MODULUS = 5      # inner validation = fit documents whose digest % 5 == 0
OFFSET_GRID = [round(-4.0 + 0.01 * i, 2) for i in range(801)]


def fit_plain(rows, kind, class_weight=None):
    """Fit the frozen estimator on rows[r][5][kind]; return (model, vector)."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    vector = DictVectorizer(sparse=True, sort=True)
    with threadpool_limits(limits=1):
        train_x = vector.fit_transform([r[5][kind] for r in rows])
        parameters = dict(NW['CTX']['MODEL'])
        parameters['class_weight'] = class_weight
        model = LogisticRegression(**parameters).fit(train_x, [r[4] for r in rows])
    return model, vector, train_x


def scores_of(vectors):
    return tuple(map(int, vectors))


def inner_selection(fit):
    """Document-grouped inner split of the FIT set; returns offset + audit."""
    import numpy as np

    codes = sorted({r[0] for r in fit})
    inner_docs = {c for c in codes
                  if int.from_bytes(sha256(c.encode('ascii')).digest()[:4], 'big') % INNER_MODULUS == 0}
    require(5 <= len(inner_docs) <= 20, 'implausible inner validation document count')
    inner_fit = [r for r in fit if r[0] not in inner_docs]
    inner_val = [r for r in fit if r[0] in inner_docs]
    require(inner_fit and inner_val, 'empty inner split')
    require({r[0] for r in inner_fit}.isdisjoint(r[0] for r in inner_val),
            'inner split shares documents')

    model, vector, train_x = fit_plain(inner_fit, 'poslemma')
    gold = np.asarray([r[4] for r in inner_val])
    logits = model.decision_function(vector.transform([r[5]['poslemma'] for r in inner_val]))
    table = []
    for offset in OFFSET_GRID:
        table.append(f1_positive(gold, (logits + offset > 0).astype(int)))
    best = max(table)
    winners = [OFFSET_GRID[i] for i, value in enumerate(table) if abs(value - best) < 1e-12]
    offset = min(winners, key=lambda c: (abs(c), c))
    return offset, {
        'modulus': INNER_MODULUS,
        'rule': 'inner validation = fit documents whose first four SHA-256 bytes'
                ' (big-endian) modulo 5 equal 0',
        'inner_fit': NW['split_summary'](inner_fit),
        'inner_validation': NW['split_summary'](inner_val),
        'grid': {'minimum': OFFSET_GRID[0], 'maximum': OFFSET_GRID[-1],
                 'step': 0.01, 'points': len(OFFSET_GRID)},
        'selected_offset': offset,
        'tied_offsets': len(winners),
        'inner_validation_f1_at_selected_offset': best,
        'inner_validation_f1_at_zero_offset': table[OFFSET_GRID.index(0.0)],
        'threshold_rule': 'predict positive iff inner-split decision_function + offset > 0',
        'holdout_used_for_selection': False,
    }


def cluster_bootstrap(series, gold, clusters):
    """Percentile CIs per arm and per delta, cluster-resampled documents."""
    import numpy as np

    names = list(series)
    unique = sorted(set(clusters))
    per_cluster = [np.flatnonzero(np.asarray(clusters) == code) for code in unique]
    table = np.empty((BOOT_DRAWS, len(names)))
    rng = np.random.default_rng(BOOT_SEED)
    for draw in range(BOOT_DRAWS):
        picked = rng.integers(len(unique), size=len(unique))
        rows = np.concatenate([per_cluster[i] for i in picked])
        for ni, name in enumerate(names):
            table[draw, ni] = f1_positive(gold[rows], series[name][rows])
    columns = {name: [round(v, 6) for v in np.percentile(table[:, ni], [2.5, 97.5])]
               for ni, name in enumerate(names)}
    index = {name: ni for ni, name in enumerate(names)}
    deltas = {}
    for name in names:
        for base in ('lexical_lookup', 'poslemma'):
            if name == base:
                continue
            column = table[:, index[name]]
            reference = table[:, index[base]]
            deltas[f'{name}-{base}'] = [round(v, 6) for v in
                                        np.percentile(column - reference, [2.5, 97.5])]
    return {'per_arm_cluster_bootstrap': columns, 'delta_cluster_bootstrap': deltas}, table


def iid_bootstrap(series, gold):
    import numpy as np

    names = list(series)
    draws = 1000
    table = np.empty((draws, len(names)))
    rng = np.random.default_rng(BOOT_SEED + 1)
    for draw in range(draws):
        rows = rng.integers(len(gold), size=len(gold))
        for ni, name in enumerate(names):
            table[draw, ni] = f1_positive(gold[rows], series[name][rows])
    return {name: [round(v, 6) for v in np.percentile(table[:, ni], [2.5, 97.5])]
            for ni, name in enumerate(names)}


def verdict(arms, deltas):
    """Apply the card's decision rule verbatim to the frozen numbers."""
    adjusted = [a for a in ARMS if a != 'poslemma']
    best = max(adjusted, key=lambda a: arms[a]['positive_f1'])
    best_f1 = arms[best]['positive_f1']
    low, high = deltas[f'{best}-lexical_lookup']
    closes_by_point = bool(best_f1 >= EXPECTED_LOOKUP_F1)
    closes_by_ci = bool(low <= 0.0 <= high)
    persists = bool(best_f1 <= EXPECTED_LOOKUP_F1 - 0.02 and (low > 0.0 or high < 0.0))
    if closes_by_point or closes_by_ci:
        outcome = 'gap_closes'
    elif persists:
        outcome = 'feature_gap_persists'
    else:
        outcome = 'indeterminate'
    return {
        'best_adjusted_arm': best,
        'best_adjusted_arm_f1': best_f1,
        'lookup_f1': EXPECTED_LOOKUP_F1,
        'point_delta': best_f1 - EXPECTED_LOOKUP_F1,
        'delta_cluster_ci_arm_minus_lookup': [low, high],
        'lookup_minus_arm_cluster_ci': [-high, -low],
        'closes_by_point': closes_by_point,
        'closes_by_ci_includes_zero': closes_by_ci,
        'feature_gap_rule_fires': persists,
        'outcome': outcome,
        'rule': 'Gap closes if best adjusted arm F1 >= 0.453125, or cluster 95% CI '
                'for (lookup - arm) includes 0. Feature gap persists if best arm stays '
                '>= 0.02 below lookup with a CI excluding 0. Otherwise indeterminate.',
    }


def main():
    from importlib.metadata import version

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('baby_zip', type=Path)
    args = cli.parse_args()

    fit, validation, audit, missing, multiword, checks = NW['build'](args.inputs, args.baby_zip)
    require(NW['split_summary'](fit) == EXPECTED_FIT
            and NW['split_summary'](validation) == EXPECTED_VALIDATION,
            'split sizes differ from 2026-11-23 run')

    def center(row):
        return next(iter(row[5]['center']))

    counts = (Counter(), Counter())
    for row in fit:
        counts[row[4]][center(row)] += 1
    centers = [center(r) for r in validation]
    seen = tuple(c in counts[0] or c in counts[1] for c in centers)
    lexical = tuple(int(counts[1][c] > counts[0][c]) for c in centers)

    predictions = {'lexical_lookup': lexical}
    model_info = {}
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        # Gate model: window1 must reproduce the stored 2026-11-23 confusion.
        model, vector, train_x = fit_plain(fit, 'window1')
        predictions['window1_gate'] = scores_of(model.predict(vector.transform(
            [r[5]['window1'] for r in validation])))
        model_info['window1_gate'] = {'fit_features': int(train_x.shape[1]),
                                      'iterations': int(model.n_iter_[0])}
        # Arm 1: plain poslemma (reproduction).
        for arm, weight in (('poslemma', None), ('poslemma_balanced', 'balanced')):
            model, vector, train_x = fit_plain(fit, 'poslemma', class_weight=weight)
            predictions[arm] = scores_of(model.predict(vector.transform(
                [r[5]['poslemma'] for r in validation])))
            model_info[arm] = {'fit_features': int(train_x.shape[1]),
                               'iterations': int(model.n_iter_[0]),
                               'class_weight': weight}
        # Arm 3: threshold shift selected on the fit-set inner split only.
        offset, offset_audit = inner_selection(fit)
        model, vector, train_x = fit_plain(fit, 'poslemma')
        logits = model.decision_function(vector.transform([r[5]['poslemma'] for r in validation]))
        predictions['poslemma_threshold'] = scores_of(logits + offset > 0)
        model_info['poslemma_threshold'] = {'fit_features': int(train_x.shape[1]),
                                            'iterations': int(model.n_iter_[0]),
                                            'selected_offset': offset,
                                            'refit_on_full_fit_set': True}
        # Arm 4: poslemma stacked with +-1 window unigrams.
        merged = [{**r[5]['poslemma'], **r[5]['window1']} for r in fit]
        merged_val = [{**r[5]['poslemma'], **r[5]['window1']} for r in validation]
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        from threadpoolctl import threadpool_limits
        vector = DictVectorizer(sparse=True, sort=True)
        train_x = vector.fit_transform(merged)
        model = LogisticRegression(**NW['CTX']['MODEL']).fit(train_x, [r[4] for r in fit])
        predictions['poslemma_window1'] = scores_of(model.predict(vector.transform(merged_val)))
        model_info['poslemma_window1'] = {'fit_features': int(train_x.shape[1]),
                                          'iterations': int(model.n_iter_[0]),
                                          'class_weight': None}

    # Hard gates before any new score is trusted.
    gate = PREV['metrics']((validation[i][4], predictions['window1_gate'][i])
                           for i in range(len(validation)))
    require({k: gate[k] for k in ('tp', 'fp', 'tn', 'fn')} == EXPECTED_WINDOW1,
            'window1 does not reproduce the 2026-11-23 confusion counts')
    lookup = PREV['metrics']((validation[i][4], predictions['lexical_lookup'][i])
                             for i in range(len(validation)))
    require(abs(lookup['positive_f1'] - EXPECTED_LOOKUP_F1) < 1e-12,
            'lexical comparator drifted')
    plain = PREV['metrics']((validation[i][4], predictions['poslemma'][i])
                            for i in range(len(validation)))
    require(abs(plain['positive_f1'] - EXPECTED_POSLEMMA_F1) < 1e-12,
            'plain poslemma does not reproduce the 2026-11-29 F1')

    # Only after predictions are frozen: the 2026-11-23 alignment verification.
    sentence_count, target_sentence_count, aligned_count = NW['CTX']['verify_alignment'](
        checks, args.inputs / 'train.zip')

    gold = np.asarray([r[4] for r in validation])
    groups = {}
    scores = {}
    for group, select in [('overall', None), ('seen_center', True), ('unseen_center', False)]:
        mask = np.array([select is None or value == select for value in seen])
        indices = np.flatnonzero(mask)
        groups[group] = mask
        scores[group] = {'targets': int(len(indices)), 'positives': int(gold[indices].sum())}
        for name, preds in predictions.items():
            scores[group][name] = PREV['metrics']((validation[i][4], preds[i]) for i in indices)

    series = {name: np.asarray(preds) for name, preds in predictions.items()}
    cluster_ids = [r[0] for r in validation]
    boot_cluster, table = cluster_bootstrap(series, gold, cluster_ids)
    columns = boot_cluster['per_arm_cluster_bootstrap']
    require(columns['lexical_lookup'] == EXPECTED_LOOKUP_CI
            and columns['poslemma'] == EXPECTED_POSLEMMA_CI,
            'cluster bootstrap does not reproduce the 2026-11-29 intervals')
    boot_iid = iid_bootstrap(series, gold)
    require([round(float(v), 6) for v in np.percentile(table[:, 0], [2.5, 97.5])] == EXPECTED_LOOKUP_CI,
            'bootstrap table misaligned with arm order')

    arms = {name: scores['overall'][name] for name in
            ('lexical_lookup', 'poslemma', 'poslemma_balanced', 'poslemma_threshold',
             'poslemma_window1')}
    decision = verdict(arms, boot_cluster['delta_cluster_bootstrap'])

    print(json.dumps({
        'dataset': 'VUA All POS official train targets only; not official test or DeepMet',
        'question': 'Is the poslemma vs lexical-lookup F1 gap an estimator/prior artifact '
                    'or a feature gap?',
        'split': 'Hold out if big-endian first four SHA-256 bytes of exact uppercase ASCII '
                 'BNC code < 0x33333333.',
        'fit': NW['split_summary'](fit), 'validation': NW['split_summary'](validation),
        'overlap': {'documents': 0, 'fragments': 0, 'target_ids': 0},
        'alignment': {**audit, 'ets_training_sentence_rows': sentence_count,
                      'target_bearing_sentences': target_sentence_count,
                      'aligned_targets': aligned_count,
                      'marker_stripped_reference_parity': True,
                      'training_marker_gold_disagreements': 0,
                      'annotated_pass': {'multiword_token_elements': multiword,
                                         'attribute_counts_over_all_training_tokens': dict(missing),
                                         'surface_parity_with_neutral_map': True}},
        'arms': {
            'lexical_lookup': 'Non-LR comparator: casefolded center token, positive iff train '
                              'positives > train negatives.',
            'poslemma': 'Reproduction arm: center token + CLAWS type + casefolded lemma; '
                        'C=1, class_weight=None, positive iff logit > 0.',
            'poslemma_balanced': 'Same rows and features; class_weight="balanced"; '
                                 'positive iff logit > 0.',
            'poslemma_threshold': 'Same rows and features; one constant offset added to the '
                                  'logit, selected on a document-grouped inner split of the '
                                  'fit set only; model refit on the full fit set; the same '
                                  'constant applied to the holdout. No holdout tuning.',
            'poslemma_window1': 'Union of poslemma and +-1 position-specific window unigrams; '
                                'C=1, class_weight=None, positive iff logit > 0.',
        },
        'common_protocol': 'Identical rows, SHA-256 document split, casefolded surface tokens, '
                           'DictVectorizer(sort=True) train-only vocabulary, LogisticRegression '
                           '(lbfgs, C=1, max_iter=1000, tol=1e-6, random_state=0), single thread, '
                           'ConvergenceWarning as error; arms differ only in estimator '
                           'parameters or feature dictionary.',
        'model': {'parameters': NW['CTX']['MODEL'], 'penalty': 'L2 (default)', 'threads': 1,
                  'per_arm': model_info},
        'threshold_selection': offset_audit,
        'bootstrap': {'seed': BOOT_SEED, 'draws': BOOT_DRAWS,
                      'unit': 'holdout document (11 clusters), percentile 2.5/97.5',
                      'note': 'Predictions frozen before resampling; deltas vs lookup and vs '
                              'plain poslemma; intervals reproduce the 2026-11-29 run for the '
                              'two shared arms.',
                      'iid_per_target_secondary_draws': 1000,
                      'cluster': boot_cluster, 'iid': boot_iid},
        'gates': {'window1_confusion': {k: gate[k] for k in ('tp', 'fp', 'tn', 'fn')},
                  'window1_confusion_expected': EXPECTED_WINDOW1,
                  'lookup_f1': lookup['positive_f1'],
                  'lookup_f1_expected': EXPECTED_LOOKUP_F1,
                  'poslemma_f1': plain['positive_f1'],
                  'poslemma_f1_expected': EXPECTED_POSLEMMA_F1,
                  'split_sizes_match': True,
                  'bootstrap_shared_arm_intervals_reproduced': True},
        'versions': {p: version(p) for p in
                     ('lxml', 'scikit-learn', 'numpy', 'scipy', 'threadpoolctl')},
        'scores': scores,
        'decision': decision,
        'input_sha256': PINS,
    }, indent=2))


if __name__ == '__main__':
    main()