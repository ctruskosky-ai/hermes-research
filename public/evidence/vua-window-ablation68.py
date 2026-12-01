#!/usr/bin/env python3
"""IR-04 rhetoric (t_c3f63b53): do punctuation and the sentence barrier matter
on the +-1 window arm under 68-document document-grouped CV?

Everything in this docstring was fixed before the first fit. Nothing below was
edited after a cross-validation number was seen.

QUESTION
    On the t_54370dae / t_a29ab31d protocol -- VUA All POS official train
    targets, all 68 BNC documents, 5 folds by ASCII document-code rank mod 5, no
    out-of-fold tuning -- does the window1 arm (C: centre, L:/R: immediate
    neighbours, BOS/EOS sentinels, default decision rule) change its pooled
    out-of-fold positive-class F1 when either of two neighbour-level ablations is
    applied?

    (A) punctuation-neighbour ablation: neighbour keys whose surface contains no
        alphanumeric character (R:, / L:-- / R:. ) are dropped; the centre key is
        untouched. Two-sided test of (window1_baseline - punct_dropped).
    (B) barrier-off ablation: the <BOS>/<EOS> sentence sentinels are replaced by
        the real adjacent token from the neighbouring sentence in the same
        DOCUMENT, so L:/R: keys may cross a sentence (and fragment) edge.
        Two-sided test of (window1_baseline - barrier_off).

ARMS (identical rows, fold split, vectorizer settings and estimator parameters;
only the neighbour keys differ; class_weight=None so the decision rule is the
t_a29ab31d arm of record, positive iff logit > 0)
    window1_baseline  C: centre + L: left + R: right, punctuation-only tokens
                      kept as neighbours, <BOS>/<EOS> at sentence edges. Must
                      reproduce the chain's own window1 dict for every row.
    punct_dropped     window1_baseline with every neighbour key whose surface has
                      no alphanumeric character removed; centre and any surviving
                      neighbour untouched.
    barrier_off       window1_baseline with the <BOS>/<EOS> sentinel replaced by
                      the last token of the previous sentence / first token of the
                      next sentence in document order; interior neighbours and
                      punctuation unchanged.

SENTENCE ORDERING (pre-registered, because (B) needs a document-level sequence)
    Document order is the order the sentences appear in the pinned VUAMC.xml:
    fragments in XML document order, sentences in XML document order within a
    fragment. Two assertions make that checkable rather than assumed: (i) every
    fragment's integer @n values ascend in XML order, non-numeric @n counted and
    ordered by XML position; (ii) the fragment-number sequence inside each
    document ascends in XML order. The resulting sentence sequence must cover
    exactly the 12,122 sentences of the chain's neutral token map -- no invented
    or dropped sentence. A neighbour that crosses a fragment edge stays inside
    the same document, which is what the card asks for.

PRE-REGISTERED DECISION RULES (two-sided; no post-hoc arm swapping)
    (A) DISTINGUISHABLE iff the pooled out-of-fold DOCUMENT-CLUSTER bootstrap
        95% CI for (window1_baseline - punct_dropped) excludes 0; otherwise
        NOT_DISTINGUISHABLE, reported with the interval.
    (B) DISTINGUISHABLE iff the pooled out-of-fold DOCUMENT-CLUSTER bootstrap
        95% CI for (window1_baseline - barrier_off) excludes 0; otherwise
        NOT_DISTINGUISHABLE, reported with the interval. NOT_RUNNABLE is reserved
        for a build failure in the sentence ordering above (the runner asserts it
        instead) and is not a post-hoc escape.
    No parameter is tuned on out-of-fold predictions and no threshold is searched.

FOLD RULE (fixed before the first fit)
    Sort the 68 distinct BNC document codes by ASCII; fold = rank mod 5.
    Deterministic, independent of label, feature or previous split membership.

GATES (hard assertions executed before any CV number is emitted)
    The 2026-11-23 fit/holdout split (57/75/58,702/8,697 and 11/15/13,909/2,347),
    window1 11-document confusion TP 509 / FP 179 / TN 11,383 / FN 1,838, lookup
    F1 0.453125 and plain poslemma F1 0.41859070464767617 must be reproduced; and
    the t_54370dae poslemma class_weight="balanced" 68-document run (pooled
    confusion 7,996 / 11,279 / 50,288 / 3,048; fold F1 0.5270 / 0.5678 / 0.6011 /
    0.4339 / 0.5558) must be reproduced from the same fold split, which is what
    proves the folds are unchanged.

CONFIDENCE
    Pooled out-of-fold predictions are frozen first, then resampled by DOCUMENT
    (68 clusters, 2,000 draws, numpy default_rng seed 20261130, percentile
    2.5/97.5); an iid per-target bootstrap (1,000 draws) is reported as secondary
    only. The count-based resampler is asserted identical to a direct
    row-concatenating resampler on the first 25 draws.

Stdout is aggregate JSON only: premise/counts audit, fold table, pooled
out-of-fold confusions, intervals, decision-rule audit, gates, input hashes and
library versions. No per-token rows, no corpus text.

Usage: python vua-window-ablation68.py INPUT_DIR BABY_ZIP
INPUT_DIR holds current.xml, starter.zip, train.zip; BABY_ZIP is Oxford
2553.zip. Python 3.14.9, lxml 6.0.2, scikit-learn 1.8.0, NumPy 2.5.5,
SciPy 1.18.1, threadpoolctl 3.8.0.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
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
DECISION_RULE_A = (
    'Punctuation-neighbour ablation: DISTINGUISHABLE only if the pooled '
    'out-of-fold document-cluster bootstrap 95% CI for (window1_baseline - '
    'punct_dropped) excludes 0; otherwise NOT_DISTINGUISHABLE, reported with the '
    'interval. Two-sided; no post-hoc arm swapping.')
DECISION_RULE_B = (
    'Barrier-off ablation: DISTINGUISHABLE only if the pooled out-of-fold '
    'document-cluster bootstrap 95% CI for (window1_baseline - barrier_off) '
    'excludes 0; otherwise NOT_DISTINGUISHABLE, reported with the interval. '
    'Two-sided; no post-hoc arm swapping; NOT_RUNNABLE is reserved for a failure '
    'to build document-level sentence order, which this runner asserts.')
SENTENCE_ORDER_RULE = (
    'Document order is the order sentences appear in the pinned VUAMC.xml: '
    'fragments in XML document order, sentences in XML document order within a '
    'fragment. Integer @n order is asserted identical to XML order; non-numeric '
    '@n are ordered by XML position and counted. The sequence must cover exactly '
    'the sentences of the chain neutral token map.')
BOOT_SEED = 20261130
BOOT_DRAWS = 2000
IID_DRAWS = 1000
CLUSTER_CHECK_DRAWS = 25
ARMS = ('window1_baseline', 'punct_dropped', 'barrier_off')
COMPARISONS = (('window1_baseline', 'punct_dropped'), ('window1_baseline', 'barrier_off'))
NEIGHBOUR_PREFIXES = ('L:', 'R:')

# ---- Frozen gate constants --------------------------------------------------
EXPECTED_FIT = {'documents': 57, 'fragments': 75, 'targets': 58702, 'positives': 8697}
EXPECTED_VALIDATION = {'documents': 11, 'fragments': 15, 'targets': 13909, 'positives': 2347}
EXPECTED_WINDOW1 = {'tp': 509, 'fp': 179, 'tn': 11383, 'fn': 1838}
EXPECTED_LOOKUP_F1 = 0.453125
EXPECTED_POSLEMMA_F1 = 0.41859070464767617
EXPECTED_BALANCED_POOLED = {'tp': 7996, 'fp': 11279, 'tn': 50288, 'fn': 3048,
                            'positive_f1': 0.527458029618391}
EXPECTED_BALANCED_FOLDS = (
    (1284, 1894, 411, 0.5269854299199672),
    (1625, 1925, 549, 0.5677847658979734),
    (1575, 1501, 589, 0.601145038167939),
    (1824, 4029, 731, 0.43387250237868696),
    (1688, 1930, 768, 0.5558116562397103),
)
GOLD_PIN = 'dabe7386ba29f222a0be299002b1b0f2954c99099518f7b23543c47e6641cb27'
FRAG = re.compile(r'([a-z0-9]{3})-fragment([0-9]+)')
XML_ID = NW['XMLNS'] + 'id'
TEI = NW['TEI']


def has_alnum(text):
    return any(ch.isalnum() for ch in text)


def drop_punct_neighbours(features):
    """Drop L:/R: keys whose surface has no alphanumeric character."""
    return {key: value for key, value in features.items()
            if not (key.startswith(NEIGHBOUR_PREFIXES) and not has_alnum(key[2:]))}


def window1_features(tokens, offset, prev_tokens, next_tokens, mode):
    """C:/L:/R: keys. mode 'baseline' keeps sentinels, 'barrier_off' crosses."""
    surface = tokens[offset - 1][0].casefold()
    left = tokens[offset - 2][0].casefold() if offset > 1 else None
    right = tokens[offset][0].casefold() if offset < len(tokens) else None
    if mode == 'barrier_off':
        if left is None:
            left = prev_tokens[-1][0].casefold() if prev_tokens else '<BOS>'
        if right is None:
            right = next_tokens[0][0].casefold() if next_tokens else '<EOS>'
    return {'C:' + surface: 1,
            'L:' + (left if left is not None else '<BOS>'): 1,
            'R:' + (right if right is not None else '<EOS>'): 1}


def document_sentence_order(xml, fragments):
    """code -> [(frag, sentence), ...] in pinned-XML document order.

    Asserts fragment-number ascent within a document and integer-@n ascent
    within a fragment, and counts non-numeric sentence numbers.
    """
    from lxml import etree

    root = etree.parse(str(xml)).getroot()
    per_document = defaultdict(list)
    stats = {'fragments': 0, 'sentences': 0,
             'fragments_with_int_order_mismatch': 0,
             'documents_with_fragment_order_mismatch': 0,
             'non_numeric_sentence_numbers': 0,
             'duplicate_sentence_numbers_within_fragment': 0}
    seen_numeric = []
    for text in root.findall('./' + TEI + 'text/' + TEI + 'group/' + TEI + 'text'):
        fid = text.get(XML_ID)
        if fid not in fragments:
            continue
        match = FRAG.fullmatch(fid)
        require(match is not None, 'unparseable training fragment ID')
        code = match[1].upper()
        numbers = match[2]
        sentences = text.findall('.//' + TEI + 's')
        keys = [(fid, sentence.get('n')) for sentence in sentences]
        numeric = []
        for _frag, number in keys:
            if number is None or not str(number).isdigit():
                stats['non_numeric_sentence_numbers'] += 1
            else:
                numeric.append(int(number))
        if numeric != sorted(numeric):
            stats['fragments_with_int_order_mismatch'] += 1
        if len({k[1] for k in keys}) != len(keys):
            stats['duplicate_sentence_numbers_within_fragment'] += 1
        stats['fragments'] += 1
        stats['sentences'] += len(keys)
        per_document[code].append((int(numbers), keys))

    order = {}
    for code, items in per_document.items():
        numbers = [number for number, _keys in items]
        if numbers != sorted(numbers):
            stats['documents_with_fragment_order_mismatch'] += 1
        order[code] = [key for _number, keys in items for key in keys]
    require(stats['fragments_with_int_order_mismatch'] == 0,
            'integer @n order disagrees with XML order; sentence order premise fails')
    require(stats['documents_with_fragment_order_mismatch'] == 0,
            'fragment number order disagrees with XML order')
    require(stats['duplicate_sentence_numbers_within_fragment'] == 0,
            'duplicate @n inside a fragment; sentence identity is ambiguous')
    return order, stats


def neighbours(order):
    """(prev_of, next_of) sentence-key adjacency inside each document."""
    prev_of, next_of = {}, {}
    for code, keys in order.items():
        for index, key in enumerate(keys):
            prev_of[key] = keys[index - 1] if index else None
            next_of[key] = keys[index + 1] if index + 1 < len(keys) else None
    return prev_of, next_of


def fit_arm(rows, getter, class_weight=None):
    """Fit the frozen estimator on rows; getter maps a row to its feature dict."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    vector = DictVectorizer(sparse=True, sort=True)
    with threadpool_limits(limits=1):
        train_x = vector.fit_transform([getter(r) for r in rows])
        parameters = dict(NW['CTX']['MODEL'])
        parameters['class_weight'] = class_weight
        model = LogisticRegression(**parameters).fit(train_x, [r[4] for r in rows])
    return model, vector, int(train_x.shape[1]), int(model.n_iter_[0])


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

    checked = 0
    for draw in range(CLUSTER_CHECK_DRAWS):
        rows = np.concatenate([per_cluster_rows[i] for i in picks[draw]])
        for ni, name in enumerate(names):
            direct = f1_positive(gold_arr[rows], np.asarray(series[name])[rows])
            require(abs(direct - table[draw, ni]) < 1e-12,
                    'count-based cluster resampler disagrees with row resampler')
            checked += 1

    columns = {name: [round(float(v), 6) for v in np.percentile(table[:, ni], [2.5, 97.5])]
               for ni, name in enumerate(names)}
    ix = {name: ni for ni, name in enumerate(names)}
    deltas = {}
    for high_name, low_name in COMPARISONS:
        deltas[f'{high_name}-{low_name}'] = [
            round(float(v), 6) for v in
            np.percentile(table[:, ix[high_name]] - table[:, ix[low_name]], [2.5, 97.5])]
    return {'per_arm': columns, 'delta': deltas, 'resampler_crosschecks': checked}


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
    return ({name: [round(float(v), 6) for v in np.percentile(table[:, ni], [2.5, 97.5])]
             for ni, name in enumerate(names)}, table.shape[0])


def main():
    from importlib.metadata import version

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('baby_zip', type=Path)
    args = cli.parse_args()

    # Every pinned input is hashed before parsing; gold.zip is hashed only and
    # never read (the official test gold is not touched by this card).
    require(PREV['digest'](args.inputs / 'gold.zip') == GOLD_PIN,
            'unrecognized input: gold.zip')

    fit_part, hold_part, audit, missing, multiword, checks = NW['build'](
        args.inputs, args.baby_zip)
    require(NW['split_summary'](fit_part) == EXPECTED_FIT
            and NW['split_summary'](hold_part) == EXPECTED_VALIDATION,
            'split sizes differ from the 2026-11-23 run')

    # ---------- GATE PHASE: frozen 2026-11-23 and 2026-11-29 constants --------
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model, vector, _nf, _nit = fit_arm(fit_part, lambda r: r[5]['poslemma'])
        gate_poslemma = predict_arm(model, vector, hold_part, lambda r: r[5]['poslemma'])
        gate_plain = PREV['metrics']((hold_part[i][4], gate_poslemma[i])
                                     for i in range(len(hold_part)))
        require(abs(gate_plain['positive_f1'] - EXPECTED_POSLEMMA_F1) < 1e-12,
                'plain poslemma does not reproduce the 2026-11-29 F1')

        wmodel, wvec, wfit_features, _ = fit_arm(fit_part, lambda r: r[5]['window1'])
        gate_window1 = predict_arm(wmodel, wvec, hold_part, lambda r: r[5]['window1'])
        gate_w1 = PREV['metrics']((hold_part[i][4], gate_window1[i])
                                  for i in range(len(hold_part)))
        require({k: gate_w1[k] for k in ('tp', 'fp', 'tn', 'fn')} == EXPECTED_WINDOW1,
                'window1 does not reproduce the 2026-11-23 confusion counts')

        # t_54370dae gate: poslemma + class_weight="balanced" over the same folds.
        rows_all = sorted(fit_part + hold_part, key=lambda r: (r[0], r[1], r[2], r[3]))
        require(len({r[0] for r in rows_all}) == 68, 'expected 68 distinct documents')
        require(len(rows_all) == EXPECTED_FIT['targets'] + EXPECTED_VALIDATION['targets'],
                'target total differs from the two frozen splits combined')
        codes = sorted({r[0] for r in rows_all})
        fold_of = {code: rank % N_FOLDS for rank, code in enumerate(codes)}
        gate_folds = []
        for k in range(N_FOLDS):
            train = [r for r in rows_all if fold_of[r[0]] != k]
            test = [r for r in rows_all if fold_of[r[0]] == k]
            gmodel, gvec, _f, _i = fit_arm(train, lambda r: r[5]['poslemma'],
                                           class_weight='balanced')
            preds = predict_arm(gmodel, gvec, test, lambda r: r[5]['poslemma'])
            gate_folds.append(PREV['metrics']((test[i][4], preds[i])
                                              for i in range(len(test))))

    gate_lookup = lookup_predictions(fit_part, hold_part)
    gate_lookup_metrics = PREV['metrics']((hold_part[i][4], gate_lookup[i])
                                          for i in range(len(hold_part)))
    require(abs(gate_lookup_metrics['positive_f1'] - EXPECTED_LOOKUP_F1) < 1e-12,
            'lexical comparator drifted')

    gate_pooled = {k: sum(f[k] for f in gate_folds) for k in ('tp', 'fp', 'tn', 'fn')}
    require(gate_pooled == {k: EXPECTED_BALANCED_POOLED[k] for k in ('tp', 'fp', 'tn', 'fn')},
            'poslemma-balanced pooled confusion does not reproduce t_54370dae')
    gate_pooled_f1 = f1_from_counts(gate_pooled['tp'], gate_pooled['fp'], gate_pooled['fn'])
    require(abs(gate_pooled_f1 - EXPECTED_BALANCED_POOLED['positive_f1']) < 1e-12,
            'poslemma-balanced pooled F1 does not reproduce t_54370dae')
    for entry, expected in zip(gate_folds, EXPECTED_BALANCED_FOLDS):
        require((entry['tp'], entry['fp'], entry['fn'],
                 round(entry['positive_f1'], 12))
                == (expected[0], expected[1], expected[2], round(expected[3], 12)),
                'poslemma-balanced fold does not reproduce t_54370dae')

    # ---------- SENTENCE ORDER (the (B) premise) ------------------------------
    annotated, multiword = NW['annotated_sentences'](
        checks[2][0][0], args.inputs / 'current.xml', checks[1])
    require(len(annotated) == 12122, 'annotated pass sentence count changed')
    fragments = {key[0] for key in annotated}
    order, order_stats = document_sentence_order(args.inputs / 'current.xml', fragments)
    sequence = [key for keys in order.values() for key in keys]
    require(len(sequence) == len(set(sequence)) == len(annotated)
            and set(sequence) == set(annotated),
            'document sentence sequence does not cover the neutral token map exactly')
    require(sorted(order) == codes, 'document sequence does not cover the 68 fold documents')
    prev_of, next_of = neighbours(order)
    order_stats['documents'] = len(order)
    order_stats['sentences_in_sequence'] = len(sequence)
    order_stats['documents_with_multiple_fragments'] = sum(
        1 for keys in order.values() if len({k[0] for k in keys}) > 1)
    order_stats['max_sentences_in_a_document'] = max(len(keys) for keys in order.values())
    order_stats['min_sentences_in_a_document'] = min(len(keys) for keys in order.values())
    order_stats['sequence_covers_neutral_token_map'] = True
    order_stats['sentences_with_no_tokens'] = sum(1 for k in annotated if not annotated[k])
    row_fragments = {r[1] for r in rows_all}
    require(row_fragments <= fragments, 'a target row names an unknown fragment')

    # ---------- ARMS: features and premise/counts audit ----------------------
    features_by_arm = {}
    dropped_surfaces = Counter()
    counts = Counter()
    for row in rows_all:
        frag, sent, offset = row[1], row[2], row[3]
        tokens = annotated[(frag, sent)]
        prev_tokens = annotated[prev_of[(frag, sent)]] if prev_of[(frag, sent)] else ()
        next_tokens = annotated[next_of[(frag, sent)]] if next_of[(frag, sent)] else ()
        baseline = window1_features(tokens, offset, prev_tokens, next_tokens, 'baseline')
        require(baseline == row[5]['window1'],
                'window1 features differ from the existing chain')
        crossed = window1_features(tokens, offset, prev_tokens, next_tokens, 'barrier_off')
        features_by_arm[(frag, sent, offset)] = {
            'window1_baseline': baseline,
            'punct_dropped': drop_punct_neighbours(baseline),
            'barrier_off': crossed,
        }
        counts['rows'] += 1
        counts['neighbour_keys'] += sum(1 for k in baseline if k.startswith(NEIGHBOUR_PREFIXES))
        counts['bos_sentinels'] += 'L:<BOS>' in baseline
        counts['eos_sentinels'] += 'R:<EOS>' in baseline
        for delta in (-1, 1):
            index = offset - 1 + delta
            if not (0 <= index < len(tokens)):
                counts['edge_positions'] += 1
        if offset == 1 and prev_of[(frag, sent)] is not None:
            counts['rows_at_a_sentence_start_with_a_previous_sentence'] += 1
            if not prev_tokens:
                counts['empty_previous_sentence_fallbacks'] += 1
        if offset == len(tokens) and next_of[(frag, sent)] is not None:
            counts['rows_at_a_sentence_end_with_a_following_sentence'] += 1
            if not next_tokens:
                counts['empty_next_sentence_fallbacks'] += 1
        dropped = [k for k in baseline if k.startswith(NEIGHBOUR_PREFIXES) and not has_alnum(k[2:])]
        if dropped:
            counts['rows_with_a_punctuation_only_neighbour'] += 1
            counts['punctuation_neighbour_keys_dropped'] += len(dropped)
            dropped_surfaces.update(k[2:] for k in dropped)
        if features_by_arm[(frag, sent, offset)]['punct_dropped'] != baseline:
            counts['rows_changed_by_punct_ablation'] += 1
        if crossed != baseline:
            counts['rows_changed_by_barrier_ablation'] += 1
            left_cross = offset == 1 and bool(prev_tokens)
            right_cross = offset == len(tokens) and bool(next_tokens)
            counts['left_crossings'] += left_cross
            counts['right_crossings'] += right_cross
            counts['both_crossings'] += left_cross and right_cross
            for neighbour_key, crossing in (('L:', left_cross), ('R:', right_cross)):
                if not crossing:
                    continue
                source = prev_tokens if neighbour_key == 'L:' else next_tokens
                adjacent = source[-1] if neighbour_key == 'L:' else source[0]
                counts['crossing_neighbour_tokens'] += 1
                counts['crossing_neighbours_punctuation_only'] += not has_alnum(adjacent[0])
                source_key = prev_of[(frag, sent)] if neighbour_key == 'L:' else next_of[(frag, sent)]
                counts['crossings_across_a_fragment_edge'] += source_key[0] != frag
    require(counts['neighbour_keys'] == 2 * counts['rows'], 'window1 is not two neighbours per row')
    require(counts['rows_changed_by_punct_ablation'] > 0,
            'punctuation ablation has no operand; the premise fails')
    require(counts['rows_changed_by_barrier_ablation'] > 0,
            'barrier ablation has no operand; the question is NOT_RUNNABLE')
    require(counts['rows_changed_by_barrier_ablation']
            == counts['left_crossings'] + counts['right_crossings'] - counts['both_crossings'],
            'barrier ablation row accounting does not close')
    require(counts['left_crossings'] + counts['right_crossings'] == counts['crossing_neighbour_tokens'],
            'crossing token accounting does not close')
    require(counts['rows_at_a_sentence_start_with_a_previous_sentence']
            == counts['left_crossings'] + counts['empty_previous_sentence_fallbacks'],
            'sentence-start accounting does not close')
    require(counts['rows_at_a_sentence_end_with_a_following_sentence']
            == counts['right_crossings'] + counts['empty_next_sentence_fallbacks'],
            'sentence-end accounting does not close')

    premise = {
        'feature_scope': 'window1: exactly three keys per row (C: centre, L: left neighbour, '
                         'R: right neighbour), position-specific binary unigrams',
        'targets_total': counts['rows'],
        'neighbour_keys_total': counts['neighbour_keys'],
        'rows_at_a_sentence_edge_with_a_sentinel': counts['bos_sentinels'] + counts['eos_sentinels'],
        'rows_with_bos_sentinel': counts['bos_sentinels'],
        'rows_with_eos_sentinel': counts['eos_sentinels'],
        'sentence_edge_positions': counts['edge_positions'],
        'punctuation': {
            'definition': 'neighbour keys whose surface contains no alphanumeric character '
                          '(e.g. R:, / L:-- ) are dropped; centre untouched',
            'rows_with_a_punctuation_only_neighbour': counts['rows_with_a_punctuation_only_neighbour'],
            'neighbour_keys_dropped': counts['punctuation_neighbour_keys_dropped'],
            'rows_whose_feature_dict_changes': counts['rows_changed_by_punct_ablation'],
            'distinct_punctuation_surfaces_dropped': len(dropped_surfaces),
            'most_common_dropped_surfaces': dropped_surfaces.most_common(5),
        },
        'barrier': {
            'status': 'RUNNABLE',
            'definition': '<BOS>/<EOS> replaced by the last token of the previous sentence / '
                          'first token of the next sentence in document order',
            'rows_whose_feature_dict_changes': counts['rows_changed_by_barrier_ablation'],
            'left_crossings': counts['left_crossings'],
            'right_crossings': counts['right_crossings'],
            'rows_crossing_both_edges': counts['both_crossings'],
            'crossing_neighbour_tokens': counts['crossing_neighbour_tokens'],
            'crossing_neighbours_that_are_punctuation_only':
                counts['crossing_neighbours_punctuation_only'],
            'crossings_across_a_fragment_edge_within_a_document':
                counts['crossings_across_a_fragment_edge'],
            'rows_at_a_sentence_start_with_a_previous_sentence':
                counts['rows_at_a_sentence_start_with_a_previous_sentence'],
            'rows_at_a_sentence_end_with_a_following_sentence':
                counts['rows_at_a_sentence_end_with_a_following_sentence'],
            'empty_previous_sentence_fallbacks': counts['empty_previous_sentence_fallbacks'],
            'empty_next_sentence_fallbacks': counts['empty_next_sentence_fallbacks'],
        },
        'sentence_order': order_stats,
    }

    # ---------- CV PHASE -----------------------------------------------------
    fold_predictions = {}
    fold_rows_out = []
    positions = {}
    fit_info = {}
    for k in range(N_FOLDS):
        docs = [c for c in codes if fold_of[c] == k]
        require(docs, f'empty fold {k}')
        train = [r for r in rows_all if fold_of[r[0]] != k]
        test = [r for r in rows_all if fold_of[r[0]] == k]
        positions[k] = [i for i, r in enumerate(rows_all) if fold_of[r[0]] == k]
        require([rows_all[i] for i in positions[k]] == test, f'fold {k} position map drift')
        require({r[0] for r in train}.isdisjoint(r[0] for r in test),
                f'fold {k} shares documents with its training set')

        preds = {}
        for name in ARMS:
            getter = (lambda r, name=name:
                      features_by_arm[(r[1], r[2], r[3])][name])
            model, vector, n_features, iterations = fit_arm(train, getter)
            preds[name] = predict_arm(model, vector, test, getter)
            fold_predictions.setdefault(name, {})[k] = preds[name]
            fit_info.setdefault(name, []).append({'fold': k, 'features': n_features,
                                                 'iterations': iterations})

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
        entry['delta_baseline_minus_punct'] = round(
            entry['window1_baseline']['positive_f1'] - entry['punct_dropped']['positive_f1'], 12)
        entry['delta_baseline_minus_barrier'] = round(
            entry['window1_baseline']['positive_f1'] - entry['barrier_off']['positive_f1'], 12)
        entry['predictions_disagreeing_punct'] = int(sum(
            a != b for a, b in zip(preds['window1_baseline'], preds['punct_dropped'])))
        entry['predictions_disagreeing_barrier'] = int(sum(
            a != b for a, b in zip(preds['window1_baseline'], preds['barrier_off'])))
        fold_rows_out.append(entry)

    pooled_series = {}
    gold = np.asarray([r[4] for r in rows_all])
    clusters = [r[0] for r in rows_all]
    for name in ARMS:
        arr = np.full(len(rows_all), -1, dtype=np.int64)
        for k in range(N_FOLDS):
            arr[positions[k]] = np.asarray(fold_predictions[name][k], dtype=np.int64)
        require(int(arr.min()) >= 0, f'{name} left pooled positions unfilled')
        pooled_series[name] = arr

    pooled = {name: PREV['metrics']((rows_all[i][4], int(pooled_series[name][i]))
                                    for i in range(len(rows_all))) for name in ARMS}
    for name in ARMS:
        for cell in ('tp', 'fp', 'tn', 'fn'):
            require(pooled[name][cell] == sum(f[name][cell] for f in fold_rows_out),
                    f'{name} pooled {cell} is not the fold sum (pooling misaligned)')

    boot_cluster = cluster_bootstrap(pooled_series, gold, clusters)
    boot_iid, iid_draws = iid_bootstrap(pooled_series, gold)

    verdicts = {}
    for high_name, low_name in COMPARISONS:
        key = f'{high_name}-{low_name}'
        low, high = boot_cluster['delta'][key]
        distinguishable = bool(high < 0.0 or low > 0.0)
        verdicts[key] = {
            'interval': [low, high],
            'interval_excludes_zero': distinguishable,
            'pooled_delta': round(pooled[high_name]['positive_f1']
                                  - pooled[low_name]['positive_f1'], 12),
            'verdict': 'DISTINGUISHABLE' if distinguishable else 'NOT_DISTINGUISHABLE',
        }

    part_a = verdicts['window1_baseline-punct_dropped']
    part_b = verdicts['window1_baseline-barrier_off']

    print(json.dumps({
        'dataset': 'VUA All POS official train targets only; not official test or DeepMet',
        'question': 'On the t_54370dae/t_a29ab31d protocol, does the window1 arm change its '
                    'pooled out-of-fold F1 when (A) punctuation-only neighbour keys are '
                    'dropped or (B) the BOS/EOS sentence barrier is removed?',
        'decision_rules_preregistered': {'A_punctuation': DECISION_RULE_A,
                                         'B_barrier': DECISION_RULE_B},
        'fold_rule': FOLD_RULE,
        'folds': N_FOLDS,
        'fold_assignment': {'rule': FOLD_RULE, 'documents': len(codes),
                            'per_fold_document_counts': [f['documents'] for f in fold_rows_out],
                            'targets_total': len(rows_all),
                            'positives_total': int(gold.sum())},
        'sentence_order_rule': SENTENCE_ORDER_RULE,
        'premise_audit': premise,
        'arms': {
            'window1_baseline': 'C: centre + L: left + R: right, casefolded, '
                                'punctuation-only neighbours kept, <BOS>/<EOS> at sentence '
                                'edges; class_weight=None, positive iff logit > 0.',
            'punct_dropped': 'window1_baseline minus every L:/R: key whose surface contains '
                             'no alphanumeric character; centre untouched.',
            'barrier_off': 'window1_baseline with <BOS>/<EOS> replaced by the last token of '
                           'the previous sentence / first token of the next sentence in '
                           'document order; interior neighbours unchanged.',
        },
        'common_protocol': 'Identical rows, fold split, casefolded surface tokens, '
                           'DictVectorizer(sort=True) train-only vocabulary, '
                           'LogisticRegression (lbfgs, C=1, max_iter=1000, tol=1e-6, '
                           'random_state=0, class_weight=None), single thread, '
                           'ConvergenceWarning as error, positive iff logit > 0; arms '
                           'differ only in the neighbour keys.',
        'gates': {
            'window1_confusion_on_2026_11_23_split': {k: gate_w1[k] for k in ('tp', 'fp', 'tn', 'fn')},
            'window1_confusion_expected': EXPECTED_WINDOW1,
            'lookup_f1_on_2026_11_23_split': gate_lookup_metrics['positive_f1'],
            'poslemma_f1_on_2026_11_23_split': gate_plain['positive_f1'],
            'poslemma_f1_expected': EXPECTED_POSLEMMA_F1,
            'fit_split': NW['split_summary'](fit_part),
            'holdout_split': NW['split_summary'](hold_part),
            'split_sizes_match_2026_11_23': True,
            'window1_gate_fit_features': wfit_features,
            'poslemma_balanced_pooled_confusion': gate_pooled,
            'poslemma_balanced_pooled_f1': gate_pooled_f1,
            'poslemma_balanced_fold_f1': [round(f['positive_f1'], 12) for f in gate_folds],
            'poslemma_balanced_reproduces_t_54370dae': True,
            'gate_phase_completed_before_ablation_fits': True,
        },
        'fold_table': fold_rows_out,
        'pooled_out_of_fold': {
            'targets': len(rows_all), 'positives': int(gold.sum()), **pooled,
            'delta_baseline_minus_punct': round(
                pooled['window1_baseline']['positive_f1'] - pooled['punct_dropped']['positive_f1'], 12),
            'delta_baseline_minus_barrier': round(
                pooled['window1_baseline']['positive_f1'] - pooled['barrier_off']['positive_f1'], 12),
        },
        'bootstrap': {
            'seed': BOOT_SEED, 'draws': BOOT_DRAWS,
            'unit': 'document (68 clusters), percentile 2.5/97.5',
            'note': 'Pooled out-of-fold predictions frozen before resampling; count-based '
                    'cluster resampler asserted identical to a direct row-concatenating '
                    'resampler on the first 25 draws per arm.',
            'resampler_crosschecks': boot_cluster['resampler_crosschecks'],
            'iid_per_target_secondary': {'draws': iid_draws, 'intervals': boot_iid},
            'cluster_per_arm': boot_cluster['per_arm'],
            'delta': boot_cluster['delta'],
        },
        'effect_diagnostics': {
            'rows_changed_by_punct_ablation': counts['rows_changed_by_punct_ablation'],
            'rows_changed_by_barrier_ablation': counts['rows_changed_by_barrier_ablation'],
            'predictions_disagreeing_punct_pooled': int(
                (pooled_series['window1_baseline'] != pooled_series['punct_dropped']).sum()),
            'predictions_disagreeing_barrier_pooled': int(
                (pooled_series['window1_baseline'] != pooled_series['barrier_off']).sum()),
            'folds_with_any_punct_disagreement': sum(
                1 for f in fold_rows_out if f['predictions_disagreeing_punct']),
            'folds_with_any_barrier_disagreement': sum(
                1 for f in fold_rows_out if f['predictions_disagreeing_barrier']),
            'folds_barrier_ahead_of_baseline': sum(
                1 for f in fold_rows_out if f['delta_baseline_minus_barrier'] < 0),
            'folds_punct_ahead_of_baseline': sum(
                1 for f in fold_rows_out if f['delta_baseline_minus_punct'] < 0),
        },
        'model': {'parameters': NW['CTX']['MODEL'], 'penalty': 'L2 (default)', 'threads': 1,
                  'decision': 'positive iff logit > 0', 'per_arm_per_fold': fit_info},
        'decision': {
            'A_punctuation': {**part_a, 'rule': DECISION_RULE_A,
                              'verdict_domain': 'closed set {DISTINGUISHABLE, '
                                                'NOT_DISTINGUISHABLE}',
                              'comparison': 'window1_baseline - punct_dropped'},
            'B_barrier': {**part_b, 'rule': DECISION_RULE_B,
                          'verdict_domain': 'closed set {DISTINGUISHABLE, '
                                            'NOT_DISTINGUISHABLE, NOT_RUNNABLE}',
                          'comparison': 'window1_baseline - barrier_off'},
        },
        'selection_discipline': {
            'holdout_used_for_selection': False,
            'parameter_tuned_on_out_of_fold_predictions': False,
            'arms_chosen_before_scoring': list(ARMS),
            'tuned_quantities': [],
        },
        'versions': {p: version(p) for p in
                     ('lxml', 'scikit-learn', 'numpy', 'scipy', 'threadpoolctl')},
        'input_sha256': {**PINS, 'gold.zip': GOLD_PIN},
        'input_note': 'current.xml, starter.zip, train.zip and baby.zip are verified by '
                      'vua-neighbor-window.build() before parsing; gold.zip is hashed here '
                      'and never parsed or scored.',
    }, indent=2))


if __name__ == '__main__':
    main()