#!/usr/bin/env python3
"""IR-04 rhetoric (t_aaa06033): does punctuation retention change the
`class_weight="balanced"` poslemma arm under 68-document document-grouped CV?

Everything in this docstring was fixed before the first fit. Nothing below was
edited after a cross-validation number was seen.

QUESTION
    On the t_54370dae protocol -- VUA All POS official train targets, all 68
    BNC documents, 5 folds by ASCII document rank mod 5, no out-of-fold tuning
    -- does removing the punctuation that the current feature stream already
    carries change the pooled out-of-fold F1 of the balanced poslemma arm?

PREMISE AUDIT (committed before any fit; numbers reported by the runner)
    The arm of record is CENTRE-SCOPED: three keys per row, C:<casefolded
    centre surface>, P:<CLAWS type of the centre>, LM:<casefolded lemma of the
    centre>. It requests no neighbour position. Two consequences, each measured
    and asserted rather than assumed:

    (1) Punctuation. The pinned ETS tokenizer keeps punctuation: a sentence's
        whitespace token list contains punctuation-only tokens (e.g. "," "."
        "--" ) as their own tokens, and glued forms ("all-round", "let's") keep
        their inner punctuation. But a target is a word, so no target's centre
        token is punctuation-only. Token-level punctuation therefore has NO
        operand in this arm: the only punctuation the arm can carry is the
        punctuation character inside a glued centre token / lemma. The ablation
        is therefore defined in the direction that exists -- the baseline
        retains those characters (current behaviour), and the ablation removes
        them from the two token-text keys (C: and LM:). The P: key is an
        annotation label, not token text, and is left untouched.

    (2) Barrier. vua-neighbor-window.py's features_from() builds L*/R* window
        keys only inside one sentence's token list and emits <BOS>/<EOS> at its
        edges; that is the only place the chain enforces a sentence barrier.
        The poslemma arm builds no window keys at all, so no context feature
        exists that could cross a sentence or fragment boundary. There is
        therefore NO barrier to remove on this arm. Per the card, that ablation
        is reported as NOT_APPLICABLE_NO_CONTEXT_FEATURES with the supporting
        counts and is NOT substituted with an invented context arm.

ARMS (identical rows, fold split, vectorizer settings and estimator parameters;
only the feature dict of the centre token differs)
    baseline_retained  current chain: C: casefolded centre surface, P: CLAWS
                       type, LM: casefolded lemma, punctuation characters kept.
                       class_weight="balanced", positive iff logit > 0. Must
                       reproduce t_54370dae's pooled out-of-fold arm exactly.
    punct_stripped     same three keys, with every non-alphanumeric character
                       removed from the C: surface and LM: lemma keys before the
                       key is formed; P: unchanged; class_weight="balanced",
                       positive iff logit > 0. Rows whose keys do not contain
                       punctuation are unchanged by construction.

PRE-REGISTERED DECISION RULE (two-sided; no post-hoc arm swapping)
    The punctuation ablation is DISTINGUISHABLE only if the pooled out-of-fold
    DOCUMENT-CLUSTER bootstrap 95% CI for (baseline_retained - punct_stripped)
    excludes 0. Otherwise it is NOT DISTINGUISHABLE, reported with the interval.
    No parameter is tuned on out-of-fold predictions; class_weight="balanced" is
    untuned and picks no threshold.

FOLD RULE (fixed before the first fit)
    Sort the 68 distinct BNC document codes by ASCII; fold = rank mod 5.
    Deterministic, independent of label, feature or previous split membership.

GATES (hard assertions executed before any cross-validation number is emitted)
    The 2026-11-23 fit/holdout split, window1 confusion TP 509 / FP 179 /
    TN 11,383 / FN 1,838, lookup F1 0.453125 and plain poslemma F1
    0.41859070464767617 must be reproduced; and the balanced arm's pooled
    out-of-fold confusion (TP 7,996 / FP 11,279 / TN 50,288 / FN 3,048) and its
    five per-fold F1 values must equal t_54370dae's stored run.

CONFIDENCE
    Pooled out-of-fold predictions are frozen first, then resampled by DOCUMENT
    (68 clusters, 2,000 draws, numpy default_rng seed 20261130, percentile
    2.5/97.5); an iid per-target bootstrap (1,000 draws) is reported as
    secondary only. The count-based resampler is asserted identical to a direct
    row-concatenating resampler on the first 25 draws.

Stdout is aggregate JSON only: premise audit, fold table, pooled out-of-fold
confusion matrices, intervals, decision-rule audit, gates, input hashes and
library versions. No per-token rows, no corpus text.

Usage: python vua-ablation68.py INPUT_DIR BABY_ZIP
INPUT_DIR holds current.xml, starter.zip, train.zip; BABY_ZIP is Oxford
2553.zip. Python 3.14.9, lxml 6.0.2, scikit-learn 1.8.0, NumPy 2.5.5,
SciPy 1.18.1, threadpoolctl 3.8.0.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import warnings

NW = runpy.run_path(str(Path(__file__).with_name('vua-neighbor-window.py')))
PREV = NW['PREV']
require = NW['require']
PINS = NW['PINS']
f1_positive = NW['f1_positive']

# ---- Pre-registered constants (fixed before the first fit) ------------------
N_FOLDS = 5
FOLD_RULE = ('sort the distinct BNC document codes by ASCII, fold = rank mod 5; '
             'groups are whole documents')
DECISION_RULE = (
    'The punctuation ablation is DISTINGUISHABLE only if the pooled out-of-fold '
    'document-cluster bootstrap 95% CI for (baseline_retained - punct_stripped) '
    'excludes 0; otherwise NOT DISTINGUISHABLE, reported with the interval. '
    'Two-sided; no post-hoc arm swapping. The barrier ablation is outside this '
    'rule: the arm has no context features, so no sentence barrier exists to '
    'remove, and it is reported as NOT_APPLICABLE_NO_CONTEXT_FEATURES rather '
    'than substituted with an invented arm.')
BOOT_SEED = 20261130
BOOT_DRAWS = 2000
IID_DRAWS = 1000
CLUSTER_CHECK_DRAWS = 25
ARMS = ('baseline_retained', 'punct_stripped')

# ---- Frozen gate constants --------------------------------------------------
EXPECTED_FIT = {'documents': 57, 'fragments': 75, 'targets': 58702, 'positives': 8697}
EXPECTED_VALIDATION = {'documents': 11, 'fragments': 15, 'targets': 13909, 'positives': 2347}
EXPECTED_WINDOW1 = {'tp': 509, 'fp': 179, 'tn': 11383, 'fn': 1838}
EXPECTED_LOOKUP_F1 = 0.453125
EXPECTED_POSLEMMA_F1 = 0.41859070464767617
EXPECTED_BALANCED_POOLED = {'tp': 7996, 'fp': 11279, 'tn': 50288, 'fn': 3048,
                            'positive_f1': 0.527458029618391}
GOLD_PIN = 'dabe7386ba29f222a0be299002b1b0f2954c99099518f7b23543c47e6641cb27'
EXPECTED_BALANCED_FOLDS = (
    (1284, 1894, 411, 0.5269854299199672),
    (1625, 1925, 549, 0.5677847658979734),
    (1575, 1501, 589, 0.601145038167939),
    (1824, 4029, 731, 0.43387250237868696),
    (1688, 1930, 768, 0.5558116562397103),
)


def strip_punct(text):
    """Remove every non-alphanumeric character; '<NA>' if nothing remains."""
    return ''.join(ch for ch in text if ch.isalnum()) or '<NA>'


def poslemma_features(tokens, offset, strip=False):
    """Three centre-scoped keys; `strip` removes punctuation from the two
    token-text keys only (C: surface, LM: lemma). P: is an annotation label."""
    surface, pos, lemma = tokens[offset - 1]
    surface = surface.casefold()
    lemma = (lemma or '').casefold() or '<NA>'
    if strip:
        surface = strip_punct(surface)
        lemma = strip_punct(lemma)
    return {'C:' + surface: 1, 'P:' + (pos or '<NA>'): 1, 'LM:' + lemma: 1}


def audit_tokens(rows, annotated, features_by_arm):
    """Punctuation and barrier operand counts; aggregates only."""
    punct_only = mixed = tokens_total = 0
    for tokens in annotated.values():
        for surface, _pos, _lemma in tokens:
            tokens_total += 1
            if not any(ch.isalnum() for ch in surface):
                punct_only += 1
            elif any(not ch.isalnum() for ch in surface):
                mixed += 1

    centre_punct_only = centres_with = lemmas_with = changed_rows = 0
    neighbour_keys = 0
    feature_key_counts = set()
    pos_labels_with_punct = set()
    punct_within_one = 0
    for row in rows:
        frag, sent, offset = row[1], row[2], row[3]
        tokens = annotated[(frag, sent)]
        surface, pos, lemma = tokens[offset - 1]
        surface = surface.casefold()
        lemma = (lemma or '').casefold() or '<NA>'
        if not any(ch.isalnum() for ch in surface):
            centre_punct_only += 1
        if strip_punct(surface) != surface:
            centres_with += 1
        if strip_punct(lemma) != lemma:
            lemmas_with += 1
        if strip_punct(surface) != surface or strip_punct(lemma) != lemma:
            changed_rows += 1
        keys = features_by_arm[row[1], row[2], row[3]]['baseline_retained']
        feature_key_counts.add(len(keys))
        neighbour_keys += sum(1 for k in keys
                              if k.startswith(('L:', 'L1:', 'L2:', 'R:', 'R1:', 'R2:')))
        if pos and any(not ch.isalnum() for ch in pos):
            pos_labels_with_punct.add(pos)
        for delta in (-1, 1):
            index = offset - 1 + delta
            if 0 <= index < len(tokens) and not any(ch.isalnum() for ch in tokens[index][0]):
                punct_within_one += 1
                break

    require(feature_key_counts == {3}, 'poslemma arm is not three centre keys per row')
    require(neighbour_keys == 0, 'poslemma arm unexpectedly carries neighbour keys')
    return {
        'feature_scope': 'centre token only: exactly three keys per row '
                         '(C: centre surface, P: CLAWS type, LM: lemma)',
        'sentence_tokens_in_training_fragments': tokens_total,
        'punctuation_only_tokens': punct_only,
        'punctuation_only_token_share': round(punct_only / tokens_total, 6),
        'tokens_mixing_alnum_and_punctuation': mixed,
        'targets_total': len(rows),
        'target_centres_that_are_punctuation_only': centre_punct_only,
        'target_centres_with_punctuation_characters': centres_with,
        'target_lemmas_with_punctuation_characters': lemmas_with,
        'rows_whose_baseline_feature_dict_differs_after_stripping': changed_rows,
        'distinct_pos_labels_containing_a_hyphen': len(pos_labels_with_punct),
        'pos_labels_left_unchanged_note': 'P: keys are annotation labels '
                                          '(multi-tag types such as AJ0-NN1), '
                                          'not token text, and are untouched',
        'targets_with_a_punctuation_only_token_within_pm1': punct_within_one,
    }


def fit_arm(rows, getter, class_weight='balanced'):
    """Fit the frozen poslemma estimator on rows; getter maps a row to features."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    vector = DictVectorizer(sparse=True, sort=True)
    with threadpool_limits(limits=1):
        train_x = vector.fit_transform([getter(r) for r in rows])
        parameters = dict(NW['CTX']['MODEL'])
        parameters['class_weight'] = class_weight
        model = LogisticRegression(**parameters).fit(train_x, [r[4] for r in rows])
    return model, vector


def predict_arm(model, vector, rows, getter):
    return tuple(map(int, model.predict(vector.transform([getter(r) for r in rows]))))


def lookup_predictions(train, test):
    """Fixed non-LR comparator, recomputed inside the fold's training rows only."""
    counts = (Counter(), Counter())
    for row in train:
        counts[row[4]][next(iter(row[5]['center']))] += 1
    return tuple(int(counts[1][c] > counts[0][c])
                 for c in (next(iter(r[5]['center'])) for r in test))


def pair_counts(gold, pred):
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
    """Document-cluster percentile CIs; count-based, cross-checked by rows."""
    import numpy as np

    names = list(series)
    codes = sorted(set(clusters))
    index = np.asarray([codes.index(c) for c in clusters])
    n_clusters = len(codes)
    gold_arr = np.asarray(gold)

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
            table[draw, ni] = f1_from_counts(
                float(counts[name]['tp'][picked].sum()),
                float(counts[name]['fp'][picked].sum()),
                float(counts[name]['fn'][picked].sum()))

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
            if name == base:
                continue
            deltas[f'{name}-{base}'] = [
                round(float(v), 6) for v in
                np.percentile(table[:, ix[name]] - table[:, ix[base]], [2.5, 97.5])]
    return {'per_arm': columns, 'delta': deltas}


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


def main():
    from importlib.metadata import version

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('baby_zip', type=Path)
    args = cli.parse_args()

    # Every pinned input is hashed before parsing; gold.zip is hashed only and
    # never read (this card does not touch the official test gold).
    require(PREV['digest'](args.inputs / 'gold.zip') == GOLD_PIN,
            'unrecognized input: gold.zip')

    fit_part, hold_part, audit, missing, multiword, checks = NW['build'](
        args.inputs, args.baby_zip)
    require(NW['split_summary'](fit_part) == EXPECTED_FIT
            and NW['split_summary'](hold_part) == EXPECTED_VALIDATION,
            'split sizes differ from the 2026-11-23 run')
    warnings.simplefilter('error', ConvergenceWarning)

    # ---------- GATE PHASE: the frozen 2026-11-23 and 2026-11-29 constants ----
    model, vector = fit_arm(fit_part, lambda r: r[5]['poslemma'], class_weight=None)
    gate_poslemma = predict_arm(model, vector, hold_part, lambda r: r[5]['poslemma'])
    gate_plain = PREV['metrics']((hold_part[i][4], gate_poslemma[i])
                                 for i in range(len(hold_part)))
    require(abs(gate_plain['positive_f1'] - EXPECTED_POSLEMMA_F1) < 1e-12,
            'plain poslemma does not reproduce the 2026-11-29 F1')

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

    gate_lookup = lookup_predictions(fit_part, hold_part)
    gate_lookup_metrics = PREV['metrics']((hold_part[i][4], gate_lookup[i])
                                          for i in range(len(hold_part)))
    require(abs(gate_lookup_metrics['positive_f1'] - EXPECTED_LOOKUP_F1) < 1e-12,
            'lexical comparator drifted')

    # ---------- ROWS: baseline dict must equal the existing chain -------------
    rows = sorted(fit_part + hold_part, key=lambda r: (r[0], r[1], r[2], r[3]))
    require(len({r[0] for r in rows}) == 68, 'expected 68 distinct documents')
    require(len(rows) == EXPECTED_FIT['targets'] + EXPECTED_VALIDATION['targets'],
            'target total differs from the two frozen splits combined')
    codes = sorted({r[0] for r in rows})
    fold_of = {code: rank % N_FOLDS for rank, code in enumerate(codes)}

    annotated, multiword = NW['annotated_sentences'](
        checks[2][0][0], args.inputs / 'current.xml', checks[1])
    require(len(annotated) == 12122, 'annotated pass sentence count changed')

    features_by_arm = {}
    for row in rows:
        tokens = annotated[(row[1], row[2])]
        base = poslemma_features(tokens, row[3])
        require(base == row[5]['poslemma'],
                'centre features differ from the existing chain implementation')
        features_by_arm[(row[1], row[2], row[3])] = {
            'baseline_retained': base,
            'punct_stripped': poslemma_features(tokens, row[3], strip=True),
        }

    premise = audit_tokens(rows, annotated, features_by_arm)
    sentinel_positions = 2 * len({(r[1], r[2]) for r in rows})
    require(premise['target_centres_that_are_punctuation_only'] == 0,
            'a target centre is punctuation-only; the ablation premise changes')
    require(premise['rows_whose_baseline_feature_dict_differs_after_stripping'] > 0,
            'punctuation ablation has no operand at all')

    # ---------- CV PHASE ------------------------------------------------------
    fold_predictions = {}
    fold_rows_out = []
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

        preds = {}
        for name in ARMS:
            getter = (lambda r, name=name:
                      features_by_arm[(r[1], r[2], r[3])][name])
            model, vector = fit_arm(train, getter)
            preds[name] = predict_arm(model, vector, test, getter)
            fold_predictions.setdefault(name, {})[k] = preds[name]

        entry = {'fold': k,
                 'documents': len(docs),
                 'fragments': len({r[1] for r in test}),
                 'targets': len(test),
                 'positives': int(sum(r[4] for r in test)),
                 'training_documents': len(codes) - len(docs),
                 'training_targets': len(train)}
        for name in ARMS:
            entry[name] = PREV['metrics']((test[i][4], preds[name][i])
                                          for i in range(len(test)))
        entry['delta_baseline_minus_stripped'] = round(
            entry['baseline_retained']['positive_f1']
            - entry['punct_stripped']['positive_f1'], 12)
        entry['predictions_disagreeing'] = int(sum(
            a != b for a, b in zip(preds['baseline_retained'], preds['punct_stripped'])))
        fold_rows_out.append(entry)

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
    for name in ARMS:
        for cell in ('tp', 'fp', 'tn', 'fn'):
            require(pooled[name][cell] == sum(f[name][cell] for f in fold_rows_out),
                    f'{name} pooled {cell} is not the fold sum (pooling misaligned)')

    # Regression gate against t_54370dae: the retained arm is byte-identical.
    require({k: pooled['baseline_retained'][k] for k in ('tp', 'fp', 'tn', 'fn')}
            == {k: EXPECTED_BALANCED_POOLED[k] for k in ('tp', 'fp', 'tn', 'fn')},
            'baseline arm does not reproduce the t_54370dae pooled confusion')
    require(abs(pooled['baseline_retained']['positive_f1']
                - EXPECTED_BALANCED_POOLED['positive_f1']) < 1e-12,
            'baseline arm does not reproduce the t_54370dae pooled F1')
    for entry, expected in zip(fold_rows_out, EXPECTED_BALANCED_FOLDS):
        require((entry['baseline_retained']['tp'], entry['baseline_retained']['fp'],
                 entry['baseline_retained']['fn'],
                 round(entry['baseline_retained']['positive_f1'], 12))
                == (expected[0], expected[1], expected[2], round(expected[3], 12)),
                'baseline arm does not reproduce a t_54370dae fold')

    boot_cluster = cluster_bootstrap(pooled_series, gold, clusters)
    boot_iid = iid_bootstrap(pooled_series, gold)

    low, high = boot_cluster['delta']['baseline_retained-punct_stripped']
    distinguishes = bool(high < 0.0 or low > 0.0)
    verdict = 'DISTINGUISHABLE' if distinguishes else 'NOT_DISTINGUISHABLE'

    print(json.dumps({
        'dataset': 'VUA All POS official train targets only; not official test or DeepMet',
        'question': 'On the t_54370dae protocol, does removing the punctuation the '
                    'current feature stream carries change the pooled out-of-fold F1 '
                    'of the class_weight="balanced" poslemma arm?',
        'decision_rule_preregistered': DECISION_RULE,
        'fold_rule': FOLD_RULE,
        'folds': N_FOLDS,
        'fold_assignment': {'rule': FOLD_RULE, 'documents': len(codes),
                            'per_fold_document_counts': [f['documents'] for f in fold_rows_out],
                            'targets_total': len(rows),
                            'positives_total': int(gold.sum())},
        'premise_audit': {
            'punctuation': premise,
            'barrier': {
                'status': 'NOT_APPLICABLE_NO_CONTEXT_FEATURES',
                'feature_keys_per_row': 3,
                'neighbour_keys_in_arm': 0,
                'runner_barrier': 'vua-neighbor-window.features_from() limits L*/R* '
                                  'lookups to one sentence token list and emits '
                                  '<BOS>/<EOS> at its edges; the poslemma arm requests '
                                  'no window, so no context feature is built and no '
                                  'sentence or fragment boundary can be crossed or '
                                  'removed.',
                'sentence_edge_positions_where_sentinels_would_apply': sentinel_positions,
                'targets_with_a_punctuation_only_token_within_pm1': premise[
                    'targets_with_a_punctuation_only_token_within_pm1'],
                'note': 'Reported explicitly rather than substituted with an invented '
                        'context arm; the ablation does not exist for this feature set.',
            },
        },
        'arms': {
            'baseline_retained': 'Current chain: C: casefolded centre surface, P: CLAWS '
                                 'type, LM: casefolded lemma, punctuation characters '
                                 'kept; class_weight="balanced", positive iff logit > 0.',
            'punct_stripped': 'Same three keys with every non-alphanumeric character '
                              'removed from the C: surface and LM: lemma keys; P: '
                              'unchanged; class_weight="balanced", positive iff '
                              'logit > 0.',
        },
        'common_protocol': 'Identical rows, fold split, casefolded surface tokens, '
                           'DictVectorizer(sort=True) train-only vocabulary, '
                           'LogisticRegression (lbfgs, C=1, max_iter=1000, tol=1e-6, '
                           'random_state=0), class_weight="balanced", single thread, '
                           'ConvergenceWarning as error; arms differ only in the '
                           'centre feature dict.',
        'gates': {
            'window1_confusion': {k: gate_w1[k] for k in ('tp', 'fp', 'tn', 'fn')},
            'window1_confusion_expected': EXPECTED_WINDOW1,
            'lookup_f1_on_2026_11_23_split': gate_lookup_metrics['positive_f1'],
            'poslemma_f1_on_2026_11_23_split': gate_plain['positive_f1'],
            'poslemma_f1_expected': EXPECTED_POSLEMMA_F1,
            'fit_split': NW['split_summary'](fit_part),
            'holdout_split': NW['split_summary'](hold_part),
            'split_sizes_match_2026_11_23': True,
            'baseline_pooled_reproduces_t_54370dae': True,
            'baseline_folds_reproduce_t_54370dae': True,
            'gate_phase_completed_before_ablation_fits': True,
        },
        'fold_table': fold_rows_out,
        'pooled_out_of_fold': {'targets': len(rows), 'positives': int(gold.sum()),
                               **pooled,
                               'delta_baseline_minus_stripped': round(
                                   pooled['baseline_retained']['positive_f1']
                                   - pooled['punct_stripped']['positive_f1'], 12)},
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
        'effect_diagnostics': {
            'rows_with_changed_baseline_features':
                premise['rows_whose_baseline_feature_dict_differs_after_stripping'],
            'predictions_disagreeing_pooled': int(
                (pooled_series['baseline_retained']
                 != pooled_series['punct_stripped']).sum()),
            'folds_with_any_disagreeing_prediction':
                sum(1 for f in fold_rows_out if f['predictions_disagreeing']),
        },
        'decision': {
            'rule': DECISION_RULE,
            'ablation_run': 'punctuation (centre surface + lemma keys stripped)',
            'ablation_not_run': 'barrier (status NOT_APPLICABLE_NO_CONTEXT_FEATURES)',
            'interval_baseline_minus_stripped': [low, high],
            'interval_excludes_zero': distinguishes,
            'pooled_delta_baseline_minus_stripped':
                round(pooled['baseline_retained']['positive_f1']
                      - pooled['punct_stripped']['positive_f1'], 12),
            'verdict': verdict,
            'verdict_domain': 'closed set {DISTINGUISHABLE, NOT_DISTINGUISHABLE} for '
                              'the punctuation ablation only',
        },
        'selection_discipline': {
            'holdout_used_for_selection': False,
            'parameter_tuned_on_out_of_fold_predictions': False,
            'tuned_quantities': [],
            'arm_of_record': 'baseline_retained (untuned class_weight="balanced")',
        },
        'versions': {p: version(p) for p in
                     ('lxml', 'scikit-learn', 'numpy', 'scipy', 'threadpoolctl')},
        'input_sha256': {**PINS, 'gold.zip': GOLD_PIN},
        'input_note': 'current.xml, starter.zip, train.zip and baby.zip are verified '
                      'by vua-neighbor-window.build() before parsing; gold.zip is '
                      'hashed here and never parsed or scored (official test gold is '
                      'not touched by this card).',
    }, indent=2))


if __name__ == '__main__':
    main()