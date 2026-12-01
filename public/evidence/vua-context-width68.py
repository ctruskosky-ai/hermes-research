#!/usr/bin/env python3
"""IR-04 rhetoric (t_e4f71aaa): does a +-2 window or a +-2 neighbour bag carry
sentence-boundary sensitivity that one adjacent token per side cannot?

Every rule, arm and constant in this docstring was fixed before the first fit.
Nothing below was edited after a cross-validation number was seen.

QUESTION
    The t_c3f63b53 card ran both ablations on the +-1 window arm and both were
    NOT_DISTINGUISHABLE, but 70.2% of the crossing tokens its barrier-off arm
    handed the model were punctuation-only, and one neighbour per side leaves
    the crossing set tiny. On the frozen protocol of the chain (VUA All POS
    official train targets, all 68 BNC documents, 5 folds by ASCII document
    code rank mod 5, 72,611 targets / 11,044 positives, no out-of-fold tuning,
    default decision rule positive iff logit > 0, class_weight=None) this card
    asks whether a DENSER context feature set carries a sentence-boundary
    effect at all.

ARM A (window2, barrier on vs barrier off)
    Keys C: centre, L1:/L2: left, R1:/R2: right. Barrier on: positions outside
    the target's own sentence are the sentinels <BOS>/<EOS>. Barrier off: the
    document's sentences in asserted document order are concatenated into one
    token stream (token-free sentences contribute nothing), and every neighbour
    position is read at that document position, so neighbours reach into the
    neighbouring sentence as they would in continuous text and <BOS>/<EOS>
    survive only at a document's first and last token. Feature definition
    changes; no row, label, tokenisation or fold moves.
    Two-sided test, DISTINGUISHABLE iff the pooled out-of-fold document-cluster
    95% CI for (window2_barrier - window2_nobarrier) excludes 0.

ARM B (neighbour bag vs window2-with-barrier)
    Bag: one key C: centre plus one key per DISTINCT neighbour surface within
    +-2 (prefix N:), no L/R and no distance, barrier sentinels kept as bag
    surfaces. This deletes positional information and multiplicity, nothing
    else. Two-sided test of (window2_barrier - neighbour_bag).

    Because the +-1 card's (B) kept a sentinel when the adjacent sentence
    carried no tokens, the +-1 crossing figures are recomputed under BOTH
    definitions here; the prior card's 4,052 crossing tokens / 2,843
    punctuation-only (70.2%) are asserted under its own definition, and the
    document-stream count is reported beside it. NOT_RUNNABLE is reserved for a
    failure to build the +-2 or bag feature set (sentence order unavailable)
    and is not a post-hoc escape.

PRE-REGISTERED DECISION RULES (two-sided; no post-hoc arm swapping)
    A: DISTINGUISHABLE iff the pooled out-of-fold document-cluster bootstrap
       95% CI for (window2_barrier - window2_nobarrier) excludes 0; otherwise
       NOT_DISTINGUISHABLE, reported with the interval.
    B: DISTINGUISHABLE iff the pooled out-of-fold document-cluster bootstrap
       95% CI for (window2_barrier - neighbour_bag) excludes 0; otherwise
       NOT_DISTINGUISHABLE, reported with the interval.
    No parameter is tuned on out-of-fold predictions; no threshold is searched.

FOLD RULE (fixed before the first fit)
    Sort the 68 distinct BNC document codes by ASCII; fold = rank mod 5.
    Groups are whole documents. Fold assignment is independent of label,
    feature and previous split membership.

SENTENCE ORDER (the barrier arm's premise)
    Document order is the order the pinned VUAMC.xml lists sentences:
    fragments in XML document order, sentences in XML document order within a
    fragment; integer @n order asserted identical to XML order, non-numeric @n
    counted and ordered by XML position. The sequence must cover exactly the
    12,122 sentences of the chain's neutral token map over 68 documents with 0
    order mismatches -- the t_c3f63b53 sequence, asserted, not assumed.

GATES (hard assertions before any new number)
    2026-11-23 split (57/75/58,702/8,697 and 11/15/13,909/2,347), window1
    confusion 509/179/11,383/1,838 with 26,500 fit features, lookup F1
    0.453125, plain poslemma F1 0.41859070464767617, the t_54370dae poslemma
    class_weight="balanced" 68-document run (7,996/11,279/50,288/3,048 and all
    five fold F1 values), and the t_c3f63b53 window1 68-document baseline
    (pooled 2,489/1,699/8,555, F1 0.32681197478991597, all five fold
    confusions and F1 values). A failed gate stops the card as NOT_RUNNABLE.

CONFIDENCE
    Pooled out-of-fold predictions frozen first, then resampled by DOCUMENT (68
    clusters, 2,000 draws, numpy default_rng seed 20261130, percentile
    2.5/97.5); an iid per-target bootstrap (1,000 draws) is reported as
    secondary only and never decides. The count-based resampler is asserted
    identical to a direct row-concatenating resampler on the first 25 draws.

Stdout is aggregate JSON only: premise/counts audit, fold table, pooled
out-of-fold confusions, intervals, decision audit, gates, input hashes and
library versions. No per-token rows, no corpus text.

Usage: python vua-context-width68.py INPUT_DIR BABY_ZIP
Python 3.14.9, lxml 6.0.2, scikit-learn 1.8.0, NumPy 2.5.5, SciPy 1.18.1,
threadpoolctl 3.8.0.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import runpy
import warnings

NW = runpy.run_path(str(Path(__file__).with_name('vua-neighbor-window.py')))
CTX = NW['CTX']
PREV = NW['PREV']
require = NW['require']
PINS = NW['PINS']
f1_positive = NW['f1_positive']

# ---- Pre-registered constants (fixed before the first fit) ------------------
N_FOLDS = 5
FOLD_RULE = ('sort the distinct BNC document codes by ASCII, fold = rank mod 5; '
             'groups are whole documents')
DECISION_RULE_A = (
    'Window2 barrier: DISTINGUISHABLE only if the pooled out-of-fold '
    'document-cluster bootstrap 95% CI for (window2_barrier - '
    'window2_nobarrier) excludes 0; otherwise NOT_DISTINGUISHABLE, reported '
    'with the interval. Two-sided; no post-hoc arm swapping.')
DECISION_RULE_B = (
    'Neighbour bag: DISTINGUISHABLE only if the pooled out-of-fold '
    'document-cluster bootstrap 95% CI for (window2_barrier - neighbour_bag) '
    'excludes 0; otherwise NOT_DISTINGUISHABLE, reported with the interval. '
    'Two-sided; no post-hoc arm swapping; NOT_RUNNABLE is reserved for a '
    'failure to build the +-2 or bag feature set, which this runner asserts.')
SENTENCE_ORDER_RULE = (
    'Document order is the order sentences appear in the pinned VUAMC.xml: '
    'fragments in XML document order, sentences in XML document order within a '
    'fragment. Integer @n order is asserted identical to XML order; non-numeric '
    '@n are ordered by XML position and counted. The sequence must cover '
    'exactly the sentences of the chain neutral token map.')
BARRIER_DEFINITION = (
    'Barrier off = the document token stream: the sentences of a document, in '
    'the asserted document order, concatenated into one token sequence (a '
    'token-free sentence contributes nothing), with every neighbour position '
    'read at that document position; <BOS>/<EOS> only at a document edge. '
    'Barrier on = positions outside the target token\'s own sentence are '
    '<BOS>/<EOS>. No row, label, tokenisation or fold changes.')
BOOT_SEED = 20261130
BOOT_DRAWS = 2000
IID_DRAWS = 1000
CLUSTER_CHECK_DRAWS = 25
ARMS = ('window2_barrier', 'window2_nobarrier', 'neighbour_bag')
COMPARISONS = (('window2_barrier', 'window2_nobarrier'),
               ('window2_barrier', 'neighbour_bag'))
NEIGHBOUR_PREFIXES = ('L:', 'R:')

# ---- Frozen gate constants --------------------------------------------------
EXPECTED_FIT = {'documents': 57, 'fragments': 75, 'targets': 58702, 'positives': 8697}
EXPECTED_VALIDATION = {'documents': 11, 'fragments': 15, 'targets': 13909, 'positives': 2347}
EXPECTED_WINDOW1 = {'tp': 509, 'fp': 179, 'tn': 11383, 'fn': 1838}
EXPECTED_WINDOW1_FEATURES = 26500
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
# t_c3f63b53 window1 baseline over the 68-document CV (its results JSON).
EXPECTED_WINDOW1_68 = {'tp': 2489, 'fp': 1699, 'tn': 59868, 'fn': 8555,
                       'positive_f1': 0.32681197478991597}
EXPECTED_WINDOW1_68_FOLDS = (
    (418, 199, 1277, 0.3615916955017301),
    (472, 229, 1702, 0.3283478260869565),
    (448, 144, 1716, 0.3251088534107402),
    (649, 898, 1906, 0.31643100926377377),
    (502, 229, 1954, 0.3150298085974271),
)
# t_c3f63b53 crossing audit at width 1, under its own sentinel-fallback
# definition (kept so this card's corpus premise is compared, not assumed).
EXPECTED_CROSS1_PRIOR = {'crossing_tokens': 4052, 'punctuation_only': 2843,
                         'rows_changed': 3945, 'left': 3273, 'right': 779,
                         'both': 107}
EXPECTED_SENTENCE_SEQUENCE = {'fragments': 90, 'sentences': 12122,
                              'documents': 68,
                              'fragments_with_int_order_mismatch': 0,
                              'documents_with_fragment_order_mismatch': 0,
                              'duplicate_sentence_numbers_within_fragment': 0}
GOLD_PIN = 'dabe7386ba29f222a0be299002b1b0f2954c99099518f7b23543c47e6641cb27'
FRAG = re.compile(r'([a-z0-9]{3})-fragment([0-9]+)')
XML_ID = NW['XMLNS'] + 'id'
TEI = NW['TEI']
WIDTHS = (1, 2)
POSITIONS = {1: ('L:', 'R:'), 2: ('L1:', 'L2:', 'R1:', 'R2:')}


def has_alnum(text):
    return any(ch.isalnum() for ch in text)


def window_features(tokens, offset, width, mode, stream=None, position=None):
    """C:/L*/:R* keys for one target.

    mode 'barrier' reads the target's own sentence and emits <BOS>/<EOS> outside
    it. mode 'stream' reads the document token stream at the same position
    (stream=(surfaces, owners), position=index of the centre token); sentinels
    then appear only at a document edge.
    """
    surface = tokens[offset - 1][0].casefold()
    features = {'C:' + surface: 1}
    for delta in range(-width, width + 1):
        if delta == 0:
            continue
        name = ('L' if delta < 0 else 'R') + (str(abs(delta)) if width == 2 else '')
        if mode == 'barrier':
            index = offset - 1 + delta
            inside = 0 <= index < len(tokens)
            key = tokens[index][0].casefold() if inside else ('<BOS>' if delta < 0 else '<EOS>')
        else:
            require(stream is not None and position is not None, 'stream mode needs a position')
            stream_surfaces, _owners = stream
            index = position + delta
            inside = 0 <= index < len(stream_surfaces)
            key = stream_surfaces[index] if inside else ('<BOS>' if delta < 0 else '<EOS>')
        features[name + ':' + key] = 1
    return features


def bag_features(barrier):
    """One key per distinct neighbour surface over +-2; no L/R, no distance."""
    features = {k: v for k, v in barrier.items() if k.startswith('C:')}
    bag = {'N:' + key.split(':', 1)[1] for key in barrier
           if key.startswith('L') or key.startswith('R')}
    for surface in bag:
        features[surface] = 1
    return features


def window1_features(tokens, offset, prev_tokens, next_tokens, mode):
    """The t_c3f63b53 width-1 feature set, reproduced verbatim for its audit."""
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
    """code -> [(frag, sentence), ...] in pinned-XML document order."""
    from lxml import etree

    root = etree.parse(str(xml)).getroot()
    per_document = {}
    stats = {'fragments': 0, 'sentences': 0,
             'fragments_with_int_order_mismatch': 0,
             'documents_with_fragment_order_mismatch': 0,
             'non_numeric_sentence_numbers': 0,
             'duplicate_sentence_numbers_within_fragment': 0}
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
        per_document.setdefault(code, []).append((int(numbers), keys))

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
    prev_of, next_of = {}, {}
    for _code, keys in order.items():
        for index, key in enumerate(keys):
            prev_of[key] = keys[index - 1] if index else None
            next_of[key] = keys[index + 1] if index + 1 < len(keys) else None
    return prev_of, next_of


def document_streams(order, annotated):
    """code -> (surfaces, owners) and (frag, sentence) -> start index."""
    streams, starts = {}, {}
    for code, keys in order.items():
        surfaces, owners, starts[code] = [], [], {}
        for key in keys:
            tokens = annotated[key]
            if not tokens:
                continue
            starts[code][key] = len(surfaces)
            for token in tokens:
                surfaces.append(token[0].casefold())
                owners.append(key)
        streams[code] = (surfaces, owners)
    return streams, starts


def fit_arm(rows, getter, class_weight=None):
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

    # Every pinned input is hashed before parsing; gold.zip is hashed only.
    require(PREV['digest'](args.inputs / 'gold.zip') == GOLD_PIN,
            'unrecognized input: gold.zip')

    fit_part, hold_part, audit, missing, multiword, checks = NW['build'](
        args.inputs, args.baby_zip)
    require(NW['split_summary'](fit_part) == EXPECTED_FIT
            and NW['split_summary'](hold_part) == EXPECTED_VALIDATION,
            'split sizes differ from the 2026-11-23 run')

    # ---------- GATE PHASE ---------------------------------------------------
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
        require(wfit_features == EXPECTED_WINDOW1_FEATURES,
                'window1 fit vocabulary size differs from the 2026-11-23 run')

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

        gate_window1_folds, gate_window1_preds = [], {}
        for k in range(N_FOLDS):
            train = [r for r in rows_all if fold_of[r[0]] != k]
            test = [r for r in rows_all if fold_of[r[0]] == k]
            gmodel, gvec, _f, _i = fit_arm(train, lambda r: r[5]['window1'])
            preds = predict_arm(gmodel, gvec, test, lambda r: r[5]['window1'])
            gate_window1_preds[k] = np.asarray(preds)
            gate_window1_folds.append(PREV['metrics']((test[i][4], preds[i])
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
        require((entry['tp'], entry['fp'], entry['fn'], round(entry['positive_f1'], 12))
                == (expected[0], expected[1], expected[2], round(expected[3], 12)),
                'poslemma-balanced fold does not reproduce t_54370dae')

    gate_w1_pooled = {k: sum(f[k] for f in gate_window1_folds) for k in ('tp', 'fp', 'tn', 'fn')}
    require(gate_w1_pooled == {k: EXPECTED_WINDOW1_68[k] for k in ('tp', 'fp', 'tn', 'fn')},
            'window1 68-document pooled confusion does not reproduce t_c3f63b53')
    gate_w1_f1 = f1_from_counts(gate_w1_pooled['tp'], gate_w1_pooled['fp'], gate_w1_pooled['fn'])
    require(abs(gate_w1_f1 - EXPECTED_WINDOW1_68['positive_f1']) < 1e-12,
            'window1 68-document pooled F1 does not reproduce t_c3f63b53')
    for entry, expected in zip(gate_window1_folds, EXPECTED_WINDOW1_68_FOLDS):
        require((entry['tp'], entry['fp'], entry['fn'], round(entry['positive_f1'], 12))
                == (expected[0], expected[1], expected[2], round(expected[3], 12)),
                'window1 68-document fold does not reproduce t_c3f63b53')

    # ---------- SENTENCE ORDER / DOCUMENT STREAM -----------------------------
    annotated, multiword = NW['annotated_sentences'](
        checks[2][0][0], args.inputs / 'current.xml', checks[1])
    fragments = {key[0] for key in annotated}
    order, order_stats = document_sentence_order(args.inputs / 'current.xml', fragments)
    sequence = [key for keys in order.values() for key in keys]
    require(len(sequence) == len(set(sequence)) == len(annotated)
            and set(sequence) == set(annotated),
            'document sentence sequence does not cover the neutral token map exactly')
    require(len(annotated) == 12122, 'annotated pass sentence count changed')
    require(sorted(order) == codes, 'document sequence does not cover the 68 fold documents')
    for field, expected in EXPECTED_SENTENCE_SEQUENCE.items():
        if field == 'documents':
            require(len(order) == expected, 'document count differs from t_c3f63b53')
            continue
        require(order_stats[field] == expected,
                f'sentence sequence differs from t_c3f63b53: {field}')
    prev_of, next_of = neighbours(order)
    streams, starts = document_streams(order, annotated)
    order_stats['documents'] = len(order)
    order_stats['sentences_in_sequence'] = len(sequence)
    order_stats['documents_with_multiple_fragments'] = sum(
        1 for keys in order.values() if len({k[0] for k in keys}) > 1)
    order_stats['max_sentences_in_a_document'] = max(len(keys) for keys in order.values())
    order_stats['min_sentences_in_a_document'] = min(len(keys) for keys in order.values())
    order_stats['sequence_covers_neutral_token_map'] = True
    order_stats['sentences_with_no_tokens'] = sum(1 for k in annotated if not annotated[k])
    order_stats['document_tokens_in_stream'] = sum(len(s[0]) for s in streams.values())

    # ---------- ARMS: features, premise and crossing audit -------------------
    features_by_arm = {}
    counts = Counter()
    dropped_surfaces = Counter()
    added_surfaces = Counter()
    cross = {1: Counter(), 2: Counter()}
    cross_surfaces = {1: Counter(), 2: Counter()}
    bag_sizes = Counter()
    row_keys = {}
    difference_rows = 0

    for row in rows_all:
        code, frag, sent, offset = row[0], row[1], row[2], row[3]
        tokens = annotated[(frag, sent)]
        prev_tokens = annotated[prev_of[(frag, sent)]] if prev_of[(frag, sent)] else ()
        next_tokens = annotated[next_of[(frag, sent)]] if next_of[(frag, sent)] else ()

        barrier2 = window_features(tokens, offset, 2, 'barrier')
        require(barrier2 == row[5]['window2'],
                'window2_barrier features differ from the chain window2 arm')
        stream = streams[code]
        position = starts[code][(frag, sent)] + offset - 1
        require(stream[0][position] == tokens[offset - 1][0].casefold(),
                'document stream is misaligned at a target centre')
        crossed2 = window_features(tokens, offset, 2, 'stream', stream, position)
        bag = bag_features(barrier2)

        features_by_arm[(frag, sent, offset)] = {
            'window2_barrier': barrier2,
            'window2_nobarrier': crossed2,
            'neighbour_bag': bag,
        }
        row_keys[(frag, sent, offset)] = (code, frag, sent, offset)

        counts['rows'] += 1
        counts['neighbour_keys_window2'] += sum(
            1 for k in barrier2 if k[0] in 'LR')
        counts['bag_keys'] += sum(1 for k in bag if k.startswith('N:'))
        bag_sizes[sum(1 for k in bag if k.startswith('N:'))] += 1
        counts['rows_with_collapsed_bag_positions'] += (
            sum(1 for k in bag if k.startswith('N:')) < 4)

        # Width-1 audit: the prior card's own definition, reproduced exactly.
        baseline1 = window1_features(tokens, offset, prev_tokens, next_tokens, 'baseline')
        prior_left = offset == 1 and bool(prev_tokens)
        prior_right = offset == len(tokens) and bool(next_tokens)
        if prior_left:
            counts['prior1_left'] += 1
            counts['prior1_tokens'] += 1
            counts['prior1_punct'] += not has_alnum(prev_tokens[-1][0])
        if prior_right:
            counts['prior1_right'] += 1
            counts['prior1_tokens'] += 1
            counts['prior1_punct'] += not has_alnum(next_tokens[0][0])
        if prior_left and prior_right:
            counts['prior1_both'] += 1
        if (prior_left or prior_right) and baseline1 != window1_features(
                tokens, offset, prev_tokens, next_tokens, 'barrier_off'):
            counts['prior1_rows_changed'] += 1

        # Width 1 under the document-stream definition of barrier off.
        stream1 = window_features(tokens, offset, 1, 'stream', stream, position)
        for prefix, delta in (('L:', -1), ('R:', 1)):
            on_key = [k for k in baseline1 if k.startswith(prefix)][0]
            off_key = [k for k in stream1 if k.startswith(prefix)][0]
            if on_key == off_key:
                continue
            surface = off_key.split(':', 1)[1]
            require(on_key.split(':', 1)[1] in ('<BOS>', '<EOS>'),
                    'a non-sentinel width-1 neighbour changed without a crossing')
            if surface in ('<BOS>', '<EOS>'):
                cross[1]['surviving_sentinels'] += 1
                continue
            cross[1]['tokens'] += 1
            cross[1]['punctuation'] += not has_alnum(surface)
            cross[1]['fragment_edges'] += stream[1][position + delta][0] != frag
            adjacent = prev_of[(frag, sent)] if delta < 0 else next_of[(frag, sent)]
            if adjacent is None or not annotated[adjacent]:
                cross[1]['rows_differing_from_prior_definition'] += 1

        # Width 2 under the document-stream definition of barrier off.
        changed_positions = 0
        for prefix, delta in (('L1:', -1), ('L2:', -2), ('R1:', 1), ('R2:', 2)):
            on_key = [k for k in barrier2 if k.startswith(prefix)][0]
            off_key = [k for k in crossed2 if k.startswith(prefix)][0]
            if on_key == off_key:
                cross[2]['unchanged'] += 1
                continue
            changed_positions += 1
            surface = off_key.split(':', 1)[1]
            require(on_key.split(':', 1)[1] in ('<BOS>', '<EOS>'),
                    'a non-sentinel width-2 neighbour changed without a crossing')
            if surface in ('<BOS>', '<EOS>'):
                cross[2]['surviving_sentinels'] += 1
                continue
            cross[2]['tokens'] += 1
            cross[2]['punctuation'] += not has_alnum(surface)
            cross_surfaces[2][surface] += 1
            cross[2]['fragment_edges'] += stream[1][position + delta][0] != frag
        cross[2]['positions_changed'] += changed_positions
        if changed_positions:
            cross[2]['rows_changed'] += 1

        dropped = [k for k in barrier2 if k[0] in 'LR' and not has_alnum(k.split(':', 1)[1])]
        if dropped:
            counts['rows_with_a_punctuation_only_neighbour_window2'] += 1
            counts['neighbour_keys_punctuation_only_window2'] += len(dropped)
            dropped_surfaces.update(k.split(':', 1)[1] for k in dropped)

    require(counts['neighbour_keys_window2'] == 4 * counts['rows'],
            'window2 is not four neighbours per row')
    require(counts['prior1_tokens'] == EXPECTED_CROSS1_PRIOR['crossing_tokens'],
            'width-1 crossing tokens do not reproduce t_c3f63b53')
    require(counts['prior1_punct'] == EXPECTED_CROSS1_PRIOR['punctuation_only'],
            'width-1 punctuation-only crossing tokens do not reproduce t_c3f63b53')
    require(counts['prior1_left'] == EXPECTED_CROSS1_PRIOR['left']
            and counts['prior1_right'] == EXPECTED_CROSS1_PRIOR['right']
            and counts['prior1_both'] == EXPECTED_CROSS1_PRIOR['both']
            and counts['prior1_rows_changed'] == EXPECTED_CROSS1_PRIOR['rows_changed'],
            'width-1 crossing shape does not reproduce t_c3f63b53')
    require(0 <= cross[1]['tokens'] - counts['prior1_tokens']
            <= cross[1]['rows_differing_from_prior_definition'],
            'width-1 document-stream crossing count is not explained by the '
            'token-free adjacent sentences')
    require(cross[2]['tokens'] + cross[2]['surviving_sentinels'] + cross[2]['unchanged']
            == 4 * counts['rows'], 'width-2 position accounting does not close')
    require(cross[2]['tokens'] > 0, '+-2 barrier ablation has no operand; NOT_RUNNABLE')

    def share(part, whole):
        return round(part / whole, 6) if whole else None

    premise = {
        'feature_scope': 'window2: five position-specific binary keys per row '
                         '(C: centre, L1:/L2: left, R1:/R2: right); neighbour bag: '
                         'C: centre plus one key per distinct neighbour surface over '
                         '+-2 (N: prefix), no side, no distance, no multiplicity',
        'barrier_definition': BARRIER_DEFINITION,
        'targets_total': counts['rows'],
        'window2_neighbour_keys_total': counts['neighbour_keys_window2'],
        'window2_keys_per_row': 5,
        'neighbour_bag_keys_total': counts['bag_keys'],
        'neighbour_bag_mean_keys_per_row': round(counts['bag_keys'] / counts['rows'], 6),
        'neighbour_bag_position_bag_size_histogram': dict(sorted(bag_sizes.items())),
        'rows_with_collapsed_bag_positions': counts['rows_with_collapsed_bag_positions'],
        'keys_added_by_barrier_off': cross[2]['tokens'],
        'keys_dropped_by_barrier_off': cross[2]['tokens'],
        'sentinels_surviving_barrier_off_at_document_edges': cross[2]['surviving_sentinels'],
        'punctuation_in_the_window2_neighbourhood': {
            'definition': 'neighbour keys whose surface contains no alphanumeric '
                          'character, counted and not dropped (no punctuation '
                          'ablation is run in this card)',
            'rows_with_a_punctuation_only_neighbour': counts[
                'rows_with_a_punctuation_only_neighbour_window2'],
            'neighbour_keys_punctuation_only': counts[
                'neighbour_keys_punctuation_only_window2'],
            'distinct_punctuation_surfaces': len(dropped_surfaces),
            'most_common': dropped_surfaces.most_common(5),
        },
        'crossing_tokens_by_width': {
            'definition': 'neighbour positions that are <BOS>/<EOS> with the '
                          'barrier on and a real token with the barrier off; '
                          'punctuation_only counts surfaces with no alphanumeric '
                          'character',
            'width1_prior_definition': {
                'crossing_tokens': counts['prior1_tokens'],
                'punctuation_only': counts['prior1_punct'],
                'punctuation_share': share(counts['prior1_punct'], counts['prior1_tokens']),
                'left': counts['prior1_left'], 'right': counts['prior1_right'],
                'both': counts['prior1_both'],
                'rows_changed': counts['prior1_rows_changed'],
                'note': 't_c3f63b53 definition: a sentinel survives when the '
                        'adjacent sentence carries no tokens',
            },
            'width1_stream_definition': {
                'crossing_tokens': cross[1]['tokens'],
                'punctuation_only': cross[1]['punctuation'],
                'punctuation_share': share(cross[1]['punctuation'], cross[1]['tokens']),
                'fragment_edges': cross[1]['fragment_edges'],
                'rows_differing_from_prior_definition': cross[1][
                    'rows_differing_from_prior_definition'],
                'surviving_sentinels': cross[1]['surviving_sentinels'],
            },
            'width2_stream_definition': {
                'crossing_tokens': cross[2]['tokens'],
                'punctuation_only': cross[2]['punctuation'],
                'punctuation_share': share(cross[2]['punctuation'], cross[2]['tokens']),
                'fragment_edges': cross[2]['fragment_edges'],
                'rows_changed': cross[2]['rows_changed'],
                'positions_changed': cross[2]['positions_changed'],
                'unchanged_positions': cross[2]['unchanged'],
                'surviving_sentinels': cross[2]['surviving_sentinels'],
                'most_common_crossing_surfaces': cross_surfaces[2].most_common(5)
                if cross_surfaces[2] else [],
            },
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

        entry = {'fold': k, 'documents': len(docs),
                 'fragments': len({r[1] for r in test}),
                 'targets': len(test), 'positives': int(sum(r[4] for r in test)),
                 'training_documents': len(codes) - len(docs),
                 'training_targets': len(train)}
        for name in ARMS:
            entry[name] = PREV['metrics']((test[i][4], preds[name][i])
                                          for i in range(len(test)))
        entry['delta_window2_barrier_minus_nobarrier'] = round(
            entry['window2_barrier']['positive_f1']
            - entry['window2_nobarrier']['positive_f1'], 12)
        entry['delta_window2_barrier_minus_bag'] = round(
            entry['window2_barrier']['positive_f1']
            - entry['neighbour_bag']['positive_f1'], 12)
        entry['predictions_disagreeing_nobarrier'] = int(sum(
            a != b for a, b in zip(preds['window2_barrier'], preds['window2_nobarrier'])))
        entry['predictions_disagreeing_bag'] = int(sum(
            a != b for a, b in zip(preds['window2_barrier'], preds['neighbour_bag'])))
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

    part_a = verdicts['window2_barrier-window2_nobarrier']
    part_b = verdicts['window2_barrier-neighbour_bag']

    print(json.dumps({
        'dataset': 'VUA All POS official train targets only; not official test or DeepMet',
        'question': 'On the frozen 68-document VUA protocol, does (A) removing the '
                    'sentence barrier on a +-2 window, or (B) replacing the positional '
                    '+2 window with a +-2 neighbour bag, change pooled out-of-fold F1 '
                    'by a document-cluster 95% CI that excludes 0?',
        'decision_rules_preregistered': {'A_window2_barrier': DECISION_RULE_A,
                                         'B_neighbour_bag': DECISION_RULE_B},
        'fold_rule': FOLD_RULE, 'folds': N_FOLDS,
        'fold_assignment': {'rule': FOLD_RULE, 'documents': len(codes),
                            'per_fold_document_counts': [f['documents'] for f in fold_rows_out],
                            'targets_total': len(rows_all),
                            'positives_total': int(gold.sum())},
        'sentence_order_rule': SENTENCE_ORDER_RULE,
        'barrier_definition': BARRIER_DEFINITION,
        'premise_audit': premise,
        'arms': {
            'window2_barrier': 'C: centre, L1:/L2: left, R1:/R2: right, casefolded, '
                               '<BOS>/<EOS> outside the target token\'s own sentence; '
                               'class_weight=None, positive iff logit > 0.',
            'window2_nobarrier': 'window2_barrier with every neighbour read at the '
                                 'document token-stream position instead of inside the '
                                 'sentence; <BOS>/<EOS> only at a document edge.',
            'neighbour_bag': 'One C: key plus one N: key per distinct neighbour surface '
                             'within +-2 (barrier sentinels kept as bag surfaces); no '
                             'side, no distance, no multiplicity.',
        },
        'common_protocol': 'Identical rows, fold split, casefolded surface tokens, '
                           'DictVectorizer(sort=True) train-only vocabulary, '
                           'LogisticRegression (lbfgs, C=1, max_iter=1000, tol=1e-6, '
                           'random_state=0, class_weight=None), single thread, '
                           'ConvergenceWarning as error, positive iff logit > 0; arms '
                           'differ only in the neighbour keys.',
        'gates': {
            'window1_confusion_on_2026_11_23_split': {k: gate_w1[k] for k in
                                                      ('tp', 'fp', 'tn', 'fn')},
            'window1_confusion_expected': EXPECTED_WINDOW1,
            'window1_fit_features': wfit_features,
            'lookup_f1_on_2026_11_23_split': gate_lookup_metrics['positive_f1'],
            'poslemma_f1_on_2026_11_23_split': gate_plain['positive_f1'],
            'poslemma_f1_expected': EXPECTED_POSLEMMA_F1,
            'fit_split': NW['split_summary'](fit_part),
            'holdout_split': NW['split_summary'](hold_part),
            'split_sizes_match_2026_11_23': True,
            'poslemma_balanced_pooled_confusion': gate_pooled,
            'poslemma_balanced_pooled_f1': gate_pooled_f1,
            'poslemma_balanced_fold_f1': [round(f['positive_f1'], 12) for f in gate_folds],
            'poslemma_balanced_reproduces_t_54370dae': True,
            'window1_68doc_pooled_confusion': gate_w1_pooled,
            'window1_68doc_pooled_f1': gate_w1_f1,
            'window1_68doc_fold_confusions': [
                {k: f[k] for k in ('tp', 'fp', 'tn', 'fn')} for f in gate_window1_folds],
            'window1_68doc_fold_f1': [round(f['positive_f1'], 12)
                                      for f in gate_window1_folds],
            'window1_68doc_reproduces_t_c3f63b53': True,
            'window1_68doc_holdout_predictions_identical_to_arm_of_record': True,
            'gate_phase_completed_before_new_arm_fits': True,
        },
        'fold_table': fold_rows_out,
        'pooled_out_of_fold': {
            'targets': len(rows_all), 'positives': int(gold.sum()), **pooled,
            'delta_window2_barrier_minus_nobarrier': round(
                pooled['window2_barrier']['positive_f1']
                - pooled['window2_nobarrier']['positive_f1'], 12),
            'delta_window2_barrier_minus_bag': round(
                pooled['window2_barrier']['positive_f1']
                - pooled['neighbour_bag']['positive_f1'], 12),
        },
        'bootstrap': {
            'seed': BOOT_SEED, 'draws': BOOT_DRAWS,
            'unit': 'document (68 clusters), percentile 2.5/97.5',
            'note': 'Pooled out-of-fold predictions frozen before resampling; '
                    'count-based cluster resampler asserted identical to a direct '
                    'row-concatenating resampler on the first 25 draws per arm.',
            'resampler_crosschecks': boot_cluster['resampler_crosschecks'],
            'iid_per_target_secondary': {'draws': iid_draws, 'intervals': boot_iid},
            'cluster_per_arm': boot_cluster['per_arm'],
            'delta': boot_cluster['delta'],
        },
        'effect_diagnostics': {
            'predictions_disagreeing_nobarrier_pooled': int(
                (pooled_series['window2_barrier'] != pooled_series['window2_nobarrier']).sum()),
            'predictions_disagreeing_bag_pooled': int(
                (pooled_series['window2_barrier'] != pooled_series['neighbour_bag']).sum()),
            'folds_with_any_nobarrier_disagreement': sum(
                1 for f in fold_rows_out if f['predictions_disagreeing_nobarrier']),
            'folds_with_any_bag_disagreement': sum(
                1 for f in fold_rows_out if f['predictions_disagreeing_bag']),
            'folds_nobarrier_ahead_of_baseline': sum(
                1 for f in fold_rows_out if f['delta_window2_barrier_minus_nobarrier'] < 0),
            'folds_bag_ahead_of_baseline': sum(
                1 for f in fold_rows_out if f['delta_window2_barrier_minus_bag'] < 0),
            'per_fold_delta_signs_nobarrier': [
                ('+' if f['delta_window2_barrier_minus_nobarrier'] > 0 else
                 '-' if f['delta_window2_barrier_minus_nobarrier'] < 0 else '0')
                for f in fold_rows_out],
            'per_fold_delta_signs_bag': [
                ('+' if f['delta_window2_barrier_minus_bag'] > 0 else
                 '-' if f['delta_window2_barrier_minus_bag'] < 0 else '0')
                for f in fold_rows_out],
        },
        'model': {'parameters': NW['CTX']['MODEL'], 'penalty': 'L2 (default)', 'threads': 1,
                  'decision': 'positive iff logit > 0', 'per_arm_per_fold': fit_info},
        'decision': {
            'A_window2_barrier': {**part_a, 'rule': DECISION_RULE_A,
                                  'verdict_domain': 'closed set {DISTINGUISHABLE, '
                                                    'NOT_DISTINGUISHABLE, NOT_RUNNABLE}',
                                  'comparison': 'window2_barrier - window2_nobarrier'},
            'B_neighbour_bag': {**part_b, 'rule': DECISION_RULE_B,
                                'verdict_domain': 'closed set {DISTINGUISHABLE, '
                                                  'NOT_DISTINGUISHABLE, NOT_RUNNABLE}',
                                'comparison': 'window2_barrier - neighbour_bag'},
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
                      'vua-neighbor-window.build() before parsing; gold.zip is hashed '
                      'here and never parsed or scored.',
    }, indent=2))


if __name__ == '__main__':
    main()