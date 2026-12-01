#!/usr/bin/env python3
"""IR-04 rhetoric (t_d09b78f3): with punctuation-only neighbour keys replaced by
a neutral key, does the +-2 sentence-barrier effect survive, or was it the
punctuation that crossed with it?

Every rule, arm and constant in this docstring was fixed before the first fit.
Nothing below was edited after a cross-validation number was seen.

QUESTION (one falsifiable question)
    t_e4f71aaa measured, but did not decompose, the +-2 barrier effect: on the
    frozen protocol the barrier-on arm scored pooled out-of-fold F1 0.3292
    against 0.3247 with the barrier removed (delta +0.00443, document-cluster
    95% CI [+0.00094, +0.00833], DISTINGUISHABLE), while 38.5% of the 19,676
    crossing positions handed the model punctuation rather than a lexeme. This
    card asks: after every neighbour key whose surface is punctuation-only is
    replaced by one neutral key <P>, does removing the sentence barrier still
    change pooled out-of-fold F1 by an interval that excludes zero?

ARMS (three, fixed before the first fit; same rows, folds and estimator)
    B0  baseline: window2 with the barrier on, neighbour keys as published --
        C: centre, L1:/L2:/R1:/R2: neighbours, <BOS>/<EOS> outside the target
        token's own sentence. Must reproduce t_e4f71aaa exactly: pooled
        2,530/1,798/8,514, F1 0.32916991933385376, and all five fold F1 values.
    P   barrier ON, and every neighbour key whose surface contains no
        alphanumeric character is replaced by the single neutral key <P> at its
        own position prefix (L1:<P>, L2:<P>, R1:<P>, R2:<P>). Centre keys are
        untouched. Sentinels <BOS>/<EOS> contain alphanumerics and therefore
        keep their identity.
    PB  barrier OFF (neighbours read at the document token stream, as in
        t_e4f71aaa's arm A), and the same neutralisation applied to neighbour
        keys read from that stream. Sentinels then survive only at a document's
        first and last token; none do in this corpus, and that is counted.

    Neutralisation keeps the position prefix on purpose: it removes WHICH
    punctuation mark is there, not WHERE it is. Nothing else changes -- no row,
    label, tokenisation, fold or estimator parameter moves, and the feature
    definition is the only difference between arms.

PRIMARY, PRE-REGISTERED, DECISIVE RULE
    Does the barrier ablation still change pooled out-of-fold F1 by a paired
    document-cluster 95% CI that excludes zero AFTER punctuation-only neighbour
    keys are neutralised -- i.e. is (B0 - PB) DISTINGUISHABLE?
    Closed answer set:
        SURVIVES_PUNCTUATION_REMOVAL  -- the (B0 - PB) 95% CI excludes 0. The
            barrier effect is not an artefact of the punctuation that crosses
            with it. The sign is reported with it; a negative delta (PB above
            B0) also counts as an effect and is labelled as such, not hidden.
        COLLAPSES_WITHOUT_PUNCTUATION -- the (B0 - PB) 95% CI contains 0. The
            published +0.00443 does not survive removal of punctuation identity.
        NOT_RUNNABLE -- only if the neutralised feature set cannot be built,
            which this runner asserts it can (key counts, centre identity and
            the P/PB crossing accounting are all checked before the first fit).
    No post-hoc arm swapping, no threshold search, no arm added after the first
    fit, no re-reading of the primary rule after seeing a number.

SECONDARY, DESCRIPTIVE ONLY, NEVER DECISIVE
    (B0 - P): the cost of neutralising punctuation identity with the barrier
    still on. This says how much of B0's score was punctuation identity.
    (P - PB): the barrier effect net of punctuation, which with these three arms
    IS the two-way interaction (B0 - PB) - (B0 - P). Reported with its own CI
    and labelled descriptive in the page and the ledger. Neither secondary
    quantity can decide the card, and neither is reported as the primary.

FOLD RULE (unchanged, fixed before the first fit)
    Sort the 68 distinct BNC document codes by ASCII; fold = rank mod 5.
    Groups are whole documents. Fold assignment is independent of label,
    feature and previous split membership.

ORDER OF OPERATIONS (stated so the pre-registration is auditable)
    1. Input digests, split sizes and the regression gates are re-run and
       asserted, exactly as t_e4f71aaa did (window1 509/179/11,383/1,838 and
       26,500 fit features, lookup F1 0.453125, plain poslemma
       0.41859070464767617, the t_54370dae balanced poslemma run, and the
       t_c3f63b53 window1 68-document baseline with its five folds).
    2. The premise audit is computed from the feature dicts alone -- no fit --
       and asserted against the published t_e4f71aaa counts: 4 neighbour keys
       per row (290,444), 33,766 punctuation-only neighbour keys on 29,138
       rows over 20 distinct surfaces, 19,676 crossing positions on 14,546
       rows of which 7,568 are punctuation-only, 270,768 unchanged positions,
       50 fragment-edge crossings, 0 surviving sentinels.
    3. B0 is fitted on all five folds first and asserted to reproduce the
       published pooled and per-fold F1 values before any interval, verdict or
       neutralised-arm number is computed.
    4. Only then are P and PB fitted.

GATES (hard assertions before any new number)
    2026-11-23 split (57/75/58,702/8,697 and 11/15/13,909/2,347), window1
    confusion 509/179/11,383/1,838 with 26,500 fit features, lookup F1
    0.453125, plain poslemma F1 0.41859070464767617, the t_54370dae poslemma
    class_weight="balanced" 68-document run (7,996/11,279/50,288/3,048, F1
    0.527458029618391 and all five fold F1 values), the t_c3f63b53 window1
    68-document baseline (2,489/1,699/8,555, F1 0.32681197478991597, all five
    fold confusions and F1 values), and -- after the B0 fits, before any
    verdict -- the t_e4f71aaa window2 barrier-on arm (2,530/1,798/8,514, F1
    0.32916991933385376, all five fold F1 values). A failed gate stops the card
    as NOT_RUNNABLE.

CONFIDENCE
    Pooled out-of-fold predictions frozen first, then resampled by DOCUMENT by
    the t_e4f71aaa resampler itself (68 clusters, 2,000 draws, numpy
    default_rng seed 20261130, percentile 2.5/97.5), with its own count-based
    versus row-concatenating crosschecks kept intact; an iid per-target
    bootstrap (1,000 draws) is reported as secondary only and never decides.
    The B0 arm's cluster interval is asserted to equal the published
    0.299917-0.357737, which is only possible if the resampler and the frozen
    predictions are the same ones.

Stdout is aggregate JSON only: premise/counts audit, fold table, pooled
out-of-fold confusions, intervals, decision audit, gates, input hashes and
library versions. No per-token rows, no corpus text.

Usage: python vua-joint-ablation68.py INPUT_DIR BABY_ZIP
Python 3.14.9, lxml 6.0.2, scikit-learn 1.8.0, NumPy 2.5.5, SciPy 1.18.1,
threadpoolctl 3.8.0.
"""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
import warnings

HERE = Path(__file__).resolve().parent


def load_chain(relative, name):
    """Load a chain module as a real module so its globals stay mutable.

    runpy.run_path returns a copy of the globals, which would freeze the
    resampler's comparison list; importing by spec keeps one live namespace and
    lets this card re-use the published resampler with its own arm pairs.
    """
    spec = importlib.util.spec_from_file_location(name, HERE / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


CW = load_chain('vua-context-width68.py', 'chain_context_width68')
NW = CW.NW
PREV = CW.PREV
require = CW.require
PINS = CW.PINS
f1_positive = CW.f1_positive

# ---- Pre-registered constants (fixed before the first fit) ------------------
N_FOLDS = 5
ARMS = ('b0', 'p', 'pb')
COMPARISONS = (('b0', 'pb'), ('b0', 'p'), ('p', 'pb'))
DECISION_RULE = (
    'Barrier after punctuation neutralisation: SURVIVES_PUNCTUATION_REMOVAL '
    'only if the pooled out-of-fold document-cluster bootstrap 95% CI for '
    '(b0 - pb) excludes 0; COLLAPSES_WITHOUT_PUNCTUATION if that CI contains 0; '
    'NOT_RUNNABLE only if the neutralised feature set cannot be built, which '
    'this runner asserts. Two-sided; no post-hoc arm swapping; no arm added '
    'after the first fit.')
SECONDARY_RULE = (
    '(b0 - p) and (p - pb) are DESCRIPTIVE ONLY and never decisive. (p - pb) is '
    'the two-way interaction implied by the three arms: (b0 - pb) - (b0 - p).')
NEUTRAL_RULE = (
    'A neighbour key whose surface contains no alphanumeric character is '
    'replaced by the single neutral key <P> under its own position prefix; the '
    'centre key C: is never touched; <BOS>/<EOS> contain alphanumerics and keep '
    'their identity. Neutralisation removes which punctuation mark is present, '
    'not where it is.')
BARRIER_DEFINITION = CW.BARRIER_DEFINITION
FOLD_RULE = CW.FOLD_RULE
BOOT_SEED = CW.BOOT_SEED
BOOT_DRAWS = CW.BOOT_DRAWS
IID_DRAWS = CW.IID_DRAWS
POSITION_PREFIXES = ('L1', 'L2', 'R1', 'R2')
GOLD_PIN = CW.GOLD_PIN

# ---- Frozen gate constants --------------------------------------------------
EXPECTED_FIT = CW.EXPECTED_FIT
EXPECTED_VALIDATION = CW.EXPECTED_VALIDATION
EXPECTED_WINDOW1 = CW.EXPECTED_WINDOW1
EXPECTED_WINDOW1_FEATURES = CW.EXPECTED_WINDOW1_FEATURES
EXPECTED_LOOKUP_F1 = CW.EXPECTED_LOOKUP_F1
EXPECTED_POSLEMMA_F1 = CW.EXPECTED_POSLEMMA_F1
EXPECTED_BALANCED_POOLED = CW.EXPECTED_BALANCED_POOLED
EXPECTED_BALANCED_FOLDS = CW.EXPECTED_BALANCED_FOLDS
EXPECTED_WINDOW1_68 = CW.EXPECTED_WINDOW1_68
EXPECTED_WINDOW1_68_FOLDS = CW.EXPECTED_WINDOW1_68_FOLDS
EXPECTED_SENTENCE_SEQUENCE = CW.EXPECTED_SENTENCE_SEQUENCE

# ---- Frozen t_e4f71aaa premises and results (the arm this card decomposes) --
# Pooled window2 barrier-on confusion and F1 from vua-context-width68-results.json.
EXPECTED_B0_POOLED = {'tp': 2530, 'fp': 1798, 'tn': 59769, 'fn': 8514,
                      'positive_f1': 0.32916991933385376}
EXPECTED_B0_FOLDS = (
    (400, 213, 9304, 1295, 0.3466204506065858),
    (513, 227, 10701, 1661, 0.3520933424845573),
    (454, 147, 10015, 1710, 0.32839059674502713),
    (636, 958, 19034, 1919, 0.3065798987707881),
    (527, 253, 10715, 1929, 0.3257107540173053),
)
EXPECTED_B0_CLUSTER = [0.299917, 0.357737]
# Premise counts the published card reported; re-derived here, not assumed.
EXPECTED_WINDOW2_NEIGHBOUR_KEYS = 290444
EXPECTED_PUNCT_KEYS = 33766
EXPECTED_PUNCT_ROWS = 29138
EXPECTED_PUNCT_SURFACES = 20
EXPECTED_CROSS_TOKENS = 19676
EXPECTED_CROSS_PUNCT = 7568
EXPECTED_CROSS_ROWS = 14546
EXPECTED_CROSS_UNCHANGED = 270768
EXPECTED_CROSS_FRAGMENT_EDGES = 50


def neutralise(features):
    """Replace punctuation-only neighbour surfaces with <P> under their prefix.

    Centre keys pass through untouched; <BOS>/<EOS> contain alphanumerics, so
    they pass through untouched as well. The position prefix survives, so the
    key count per row is unchanged and only the identity of the punctuation
    is removed.
    """
    out = {}
    for key, value in features.items():
        if ':' not in key:
            raise ValueError('malformed feature key')
        prefix, surface = key.split(':', 1)
        if prefix == 'C' or any(ch.isalnum() for ch in surface):
            out[key] = value
        else:
            out[prefix + ':<P>'] = value
    return out


def main():
    from importlib.metadata import version

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('baby_zip', type=Path)
    args = cli.parse_args()

    require(PREV['digest'](args.inputs / 'gold.zip') == GOLD_PIN,
            'unrecognized input: gold.zip')

    fit_part, hold_part, audit, missing, multiword, checks = NW['build'](
        args.inputs, args.baby_zip)
    require(NW['split_summary'](fit_part) == EXPECTED_FIT
            and NW['split_summary'](hold_part) == EXPECTED_VALIDATION,
            'split sizes differ from the 2026-11-23 run')

    # ---------- 1. GATE PHASE (no new numbers) -------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model, vector, _nf, _nit = CW.fit_arm(fit_part, lambda r: r[5]['poslemma'])
        gate_poslemma = CW.predict_arm(model, vector, hold_part,
                                       lambda r: r[5]['poslemma'])
        gate_plain = PREV['metrics']((hold_part[i][4], gate_poslemma[i])
                                     for i in range(len(hold_part)))
        require(abs(gate_plain['positive_f1'] - EXPECTED_POSLEMMA_F1) < 1e-12,
                'plain poslemma does not reproduce the 2026-11-29 F1')

        wmodel, wvec, wfit_features, _ = CW.fit_arm(fit_part, lambda r: r[5]['window1'])
        gate_window1 = CW.predict_arm(wmodel, wvec, hold_part, lambda r: r[5]['window1'])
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
            gmodel, gvec, _f, _i = CW.fit_arm(train, lambda r: r[5]['poslemma'],
                                              class_weight='balanced')
            preds = CW.predict_arm(gmodel, gvec, test, lambda r: r[5]['poslemma'])
            gate_folds.append(PREV['metrics']((test[i][4], preds[i])
                                              for i in range(len(test))))

        gate_window1_folds = []
        for k in range(N_FOLDS):
            train = [r for r in rows_all if fold_of[r[0]] != k]
            test = [r for r in rows_all if fold_of[r[0]] == k]
            gmodel, gvec, _f, _i = CW.fit_arm(train, lambda r: r[5]['window1'])
            preds = CW.predict_arm(gmodel, gvec, test, lambda r: r[5]['window1'])
            gate_window1_folds.append(PREV['metrics']((test[i][4], preds[i])
                                                      for i in range(len(test))))

    gate_lookup = CW.lookup_predictions(fit_part, hold_part)
    gate_lookup_metrics = PREV['metrics']((hold_part[i][4], gate_lookup[i])
                                          for i in range(len(hold_part)))
    require(abs(gate_lookup_metrics['positive_f1'] - EXPECTED_LOOKUP_F1) < 1e-12,
            'lexical comparator drifted')

    gate_pooled = {k: sum(f[k] for f in gate_folds) for k in ('tp', 'fp', 'tn', 'fn')}
    require(gate_pooled == {k: EXPECTED_BALANCED_POOLED[k] for k in ('tp', 'fp', 'tn', 'fn')},
            'poslemma-balanced pooled confusion does not reproduce t_54370dae')
    gate_pooled_f1 = CW.f1_from_counts(gate_pooled['tp'], gate_pooled['fp'],
                                       gate_pooled['fn'])
    require(abs(gate_pooled_f1 - EXPECTED_BALANCED_POOLED['positive_f1']) < 1e-12,
            'poslemma-balanced pooled F1 does not reproduce t_54370dae')
    for entry, expected in zip(gate_folds, EXPECTED_BALANCED_FOLDS):
        require((entry['tp'], entry['fp'], entry['fn'], round(entry['positive_f1'], 12))
                == (expected[0], expected[1], expected[2], round(expected[3], 12)),
                'poslemma-balanced fold does not reproduce t_54370dae')

    gate_w1_pooled = {k: sum(f[k] for f in gate_window1_folds)
                      for k in ('tp', 'fp', 'tn', 'fn')}
    require(gate_w1_pooled == {k: EXPECTED_WINDOW1_68[k] for k in ('tp', 'fp', 'tn', 'fn')},
            'window1 68-document pooled confusion does not reproduce t_c3f63b53')
    gate_w1_f1 = CW.f1_from_counts(gate_w1_pooled['tp'], gate_w1_pooled['fp'],
                                   gate_w1_pooled['fn'])
    require(abs(gate_w1_f1 - EXPECTED_WINDOW1_68['positive_f1']) < 1e-12,
            'window1 68-document pooled F1 does not reproduce t_c3f63b53')
    for entry, expected in zip(gate_window1_folds, EXPECTED_WINDOW1_68_FOLDS):
        require((entry['tp'], entry['fp'], entry['fn'], round(entry['positive_f1'], 12))
                == (expected[0], expected[1], expected[2], round(expected[3], 12)),
                'window1 68-document fold does not reproduce t_c3f63b53')

    # ---------- 2. SENTENCE ORDER / DOCUMENT STREAM (unchanged chain) --------
    annotated, multiword = NW['annotated_sentences'](
        checks[2][0][0], args.inputs / 'current.xml', checks[1])
    fragments = {key[0] for key in annotated}
    order, order_stats = CW.document_sentence_order(args.inputs / 'current.xml', fragments)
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
    prev_of, next_of = CW.neighbours(order)
    streams, starts = CW.document_streams(order, annotated)
    order_stats['documents'] = len(order)
    order_stats['sentences_in_sequence'] = len(sequence)
    order_stats['documents_with_multiple_fragments'] = sum(
        1 for keys in order.values() if len({k[0] for k in keys}) > 1)
    order_stats['max_sentences_in_a_document'] = max(len(keys) for keys in order.values())
    order_stats['min_sentences_in_a_document'] = min(len(keys) for keys in order.values())
    order_stats['sequence_covers_neutral_token_map'] = True
    order_stats['sentences_with_no_tokens'] = sum(1 for k in annotated if not annotated[k])
    order_stats['document_tokens_in_stream'] = sum(len(s[0]) for s in streams.values())

    # ---------- 3. PREMISE AUDIT (no fit yet) --------------------------------
    features_by_row = {}
    counts = Counter()
    punct_surfaces_b0 = Counter()
    punct_surfaces_pb = Counter()
    cross_surfaces = Counter()
    neutralised_prefixes_p = Counter()
    neutralised_prefixes_pb = Counter()

    for row in rows_all:
        code, frag, sent, offset = row[0], row[1], row[2], row[3]
        tokens = annotated[(frag, sent)]
        stream = streams[code]
        position = starts[code][(frag, sent)] + offset - 1
        require(stream[0][position] == tokens[offset - 1][0].casefold(),
                'document stream is misaligned at a target centre')

        b0 = CW.window_features(tokens, offset, 2, 'barrier')
        require(b0 == row[5]['window2'],
                'b0 features differ from the chain window2 arm')
        pb_raw = CW.window_features(tokens, offset, 2, 'stream', stream, position)
        p = neutralise(b0)
        pb = neutralise(pb_raw)

        require(len(p) == len(b0) and len(pb) == len(pb_raw),
                'neutralisation changed the number of keys in a row')
        require({k: v for k, v in p.items() if k.startswith('C:')}
                == {k: v for k, v in b0.items() if k.startswith('C:')}
                == {k: v for k, v in pb.items() if k.startswith('C:')},
                'a centre key changed between arms')

        features_by_row[(frag, sent, offset)] = {'b0': b0, 'p': p, 'pb': pb}

        counts['rows'] += 1
        counts['neighbour_keys'] += sum(1 for k in b0 if k[0] in 'LR')

        # B0 punctuation-only neighbour keys: what arm P neutralises.
        b0_punct = [k for k in b0 if k[0] in 'LR'
                    and not any(ch.isalnum() for ch in k.split(':', 1)[1])]
        if b0_punct:
            counts['p_rows_touched'] += 1
            counts['p_keys_neutralised'] += len(b0_punct)
            for key in b0_punct:
                punct_surfaces_b0[key.split(':', 1)[1]] += 1
                neutralised_prefixes_p[key.split(':', 1)[0]] += 1

        # Stream-read punctuation-only neighbour keys: what arm PB neutralises.
        pb_punct = [k for k in pb_raw if k[0] in 'LR'
                    and not any(ch.isalnum() for ch in k.split(':', 1)[1])]
        if pb_punct:
            counts['pb_rows_touched'] += 1
            counts['pb_keys_neutralised'] += len(pb_punct)
            for key in pb_punct:
                punct_surfaces_pb[key.split(':', 1)[1]] += 1
                neutralised_prefixes_pb[key.split(':', 1)[0]] += 1

        # Crossing accounting under the two barrier states (unchanged rule).
        changed = 0
        for prefix, delta in (('L1', -1), ('L2', -2), ('R1', 1), ('R2', 2)):
            on_key = [k for k in b0 if k.startswith(prefix + ':')][0]
            off_key = [k for k in pb_raw if k.startswith(prefix + ':')][0]
            if on_key == off_key:
                counts['cross_unchanged'] += 1
                continue
            changed += 1
            surface = off_key.split(':', 1)[1]
            require(on_key.split(':', 1)[1] in ('<BOS>', '<EOS>'),
                    'a non-sentinel neighbour changed without a crossing')
            if surface in ('<BOS>', '<EOS>'):
                counts['cross_surviving_sentinels'] += 1
                continue
            counts['cross_tokens'] += 1
            counts['cross_punct'] += not any(ch.isalnum() for ch in surface)
            cross_surfaces[surface] += 1
            counts['cross_fragment_edges'] += stream[1][position + delta][0] != frag
        counts['cross_positions'] += changed
        if changed:
            counts['cross_rows'] += 1

        # P and PB may differ only where the barrier ablation changed a position.
        differ = sum(1 for key in p if key[0] in 'LR' and p[key] != pb.get(key))
        counts['p_pb_differing_keys'] += differ
        require(differ == changed,
                'P and PB differ at a position the barrier ablation did not change')

    require(counts['neighbour_keys'] == 4 * counts['rows'],
            'window2 is not four neighbours per row')
    require(counts['neighbour_keys'] == EXPECTED_WINDOW2_NEIGHBOUR_KEYS,
            'neighbour key total differs from t_e4f71aaa')
    require(counts['p_keys_neutralised'] == EXPECTED_PUNCT_KEYS,
            'arm P neutralised key count differs from the published punctuation count')
    require(counts['p_rows_touched'] == EXPECTED_PUNCT_ROWS,
            'arm P row count differs from the published punctuation count')
    require(len(punct_surfaces_b0) == EXPECTED_PUNCT_SURFACES,
            'distinct punctuation surfaces differ from t_e4f71aaa')
    require(counts['cross_tokens'] == EXPECTED_CROSS_TOKENS,
            'width-2 crossing token count differs from t_e4f71aaa')
    require(counts['cross_punct'] == EXPECTED_CROSS_PUNCT,
            'width-2 punctuation-only crossing count differs from t_e4f71aaa')
    require(counts['cross_rows'] == EXPECTED_CROSS_ROWS,
            'width-2 changed-row count differs from t_e4f71aaa')
    require(counts['cross_unchanged'] == EXPECTED_CROSS_UNCHANGED,
            'width-2 unchanged-position count differs from t_e4f71aaa')
    require(counts['cross_fragment_edges'] == EXPECTED_CROSS_FRAGMENT_EDGES,
            'width-2 fragment-edge crossing count differs from t_e4f71aaa')
    require(counts['cross_tokens'] + counts['cross_surviving_sentinels']
            + counts['cross_unchanged'] == 4 * counts['rows'],
            'width-2 position accounting does not close')
    # PB neutralises the in-sentence punctuation P neutralises, plus the
    # punctuation that only becomes visible when the barrier is removed.
    require(counts['pb_keys_neutralised']
            == counts['p_keys_neutralised'] + counts['cross_punct'],
            'PB neutralisation does not equal P plus the punctuation crossings')
    require(counts['p_pb_differing_keys'] == counts['cross_positions'],
            'P and PB differ at exactly the crossing positions')
    require(counts['p_keys_neutralised'] > 0 and counts['pb_keys_neutralised'] > 0,
            'no punctuation to neutralise; NOT_RUNNABLE')

    def share(part, whole):
        return round(part / whole, 6) if whole else None

    neutralised_rows_b0 = sum(
        1 for f in features_by_row.values()
        if any(':<P>' in k for k in f['p'] if k[0] in 'LR'))
    neutralised_rows_pb = sum(
        1 for f in features_by_row.values()
        if any(':<P>' in k for k in f['pb'] if k[0] in 'LR'))
    require(neutralised_rows_b0 == counts['p_rows_touched'],
            'arm P row recount disagrees')
    require(neutralised_rows_pb == counts['pb_rows_touched'],
            'arm PB row recount disagrees')

    premise = {
        'feature_scope': 'window2: five position-specific binary keys per row '
                         '(C: centre, L1:/L2: left, R1:/R2: right); arms differ '
                         'only in neighbour-key surfaces and in where neighbours '
                         'are read',
        'neutralisation_rule': NEUTRAL_RULE,
        'barrier_definition': BARRIER_DEFINITION,
        'targets_total': counts['rows'],
        'window2_neighbour_keys_total': counts['neighbour_keys'],
        'keys_per_row_all_arms': 5,
        'centre_keys_untouched': True,
        'arm_p': {
            'definition': 'barrier on; every neighbour key with a punctuation-only '
                          'surface replaced by <P> under its own prefix',
            'neighbour_keys_neutralised': counts['p_keys_neutralised'],
            'rows_touched': counts['p_rows_touched'],
            'row_share': share(counts['p_rows_touched'], counts['rows']),
            'distinct_surfaces_neutralised': len(punct_surfaces_b0),
            'most_common_surfaces': punct_surfaces_b0.most_common(5),
            'keys_by_prefix': dict(sorted(neutralised_prefixes_p.items())),
        },
        'arm_pb': {
            'definition': 'barrier off (document token stream) with the same '
                          'neutralisation applied to stream-read neighbours',
            'neighbour_keys_neutralised': counts['pb_keys_neutralised'],
            'rows_touched': counts['pb_rows_touched'],
            'row_share': share(counts['pb_rows_touched'], counts['rows']),
            'distinct_surfaces_neutralised': len(punct_surfaces_pb),
            'most_common_surfaces': punct_surfaces_pb.most_common(5),
            'keys_by_prefix': dict(sorted(neutralised_prefixes_pb.items())),
            'of_which_at_crossing_positions': counts['cross_punct'],
            'of_which_within_the_sentence': counts['p_keys_neutralised'],
        },
        'crossing_positions': {
            'definition': 'neighbour positions that are <BOS>/<EOS> with the '
                          'barrier on and a real token with the barrier off',
            'crossing_tokens': counts['cross_tokens'],
            'punctuation_only': counts['cross_punct'],
            'punctuation_share': share(counts['cross_punct'], counts['cross_tokens']),
            'rows_changed': counts['cross_rows'],
            'positions_changed': counts['cross_positions'],
            'unchanged_positions': counts['cross_unchanged'],
            'surviving_sentinels': counts['cross_surviving_sentinels'],
            'fragment_edges': counts['cross_fragment_edges'],
            'most_common_surfaces': cross_surfaces.most_common(5),
        },
        'p_matches_published_punctuation_audit': True,
        'sentence_order': order_stats,
    }

    # ---------- 4. B0 FITS FIRST, ASSERTED BEFORE ANY VERDICT ----------------
    positions = {}
    arm_predictions = {name: {} for name in ARMS}
    arm_entries = {name: {} for name in ARMS}
    fit_info = {name: [] for name in ARMS}
    gold = np.asarray([r[4] for r in rows_all])

    def run_fold(name, k):
        docs = [c for c in codes if fold_of[c] == k]
        require(docs, f'empty fold {k}')
        train = [r for r in rows_all if fold_of[r[0]] != k]
        test = [r for r in rows_all if fold_of[r[0]] == k]
        positions[k] = [i for i, r in enumerate(rows_all) if fold_of[r[0]] == k]
        require([rows_all[i] for i in positions[k]] == test,
                f'fold {k} position map drift')
        require({r[0] for r in train}.isdisjoint(r[0] for r in test),
                f'fold {k} shares documents with its training set')

        getter = (lambda r, name=name: features_by_row[(r[1], r[2], r[3])][name])
        model, vector, n_features, iterations = CW.fit_arm(train, getter)
        preds = CW.predict_arm(model, vector, test, getter)
        arm_predictions[name][k] = preds
        arm_entries[name][k] = PREV['metrics']((test[i][4], preds[i])
                                               for i in range(len(test)))
        fit_info[name].append({'fold': k, 'features': n_features,
                               'iterations': iterations})

    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for k in range(N_FOLDS):
            run_fold('b0', k)

    b0_pooled_conf = {cell: sum(arm_entries['b0'][k][cell] for k in range(N_FOLDS))
                      for cell in ('tp', 'fp', 'tn', 'fn')}
    require(b0_pooled_conf == {cell: EXPECTED_B0_POOLED[cell]
                              for cell in ('tp', 'fp', 'tn', 'fn')},
            'B0 pooled confusion does not reproduce t_e4f71aaa')
    b0_pooled_f1 = CW.f1_from_counts(b0_pooled_conf['tp'], b0_pooled_conf['fp'],
                                     b0_pooled_conf['fn'])
    require(abs(b0_pooled_f1 - EXPECTED_B0_POOLED['positive_f1']) < 1e-12,
            'B0 pooled F1 does not reproduce t_e4f71aaa 0.3292')
    for k, expected in zip(range(N_FOLDS), EXPECTED_B0_FOLDS):
        m = arm_entries['b0'][k]
        require((m['tp'], m['fp'], m['tn'], m['fn'], round(m['positive_f1'], 12))
                == (expected[0], expected[1], expected[2], expected[3],
                    round(expected[4], 12)),
                'B0 fold does not reproduce t_e4f71aaa')
    b0_reproduced = True

    # ---------- 5. NEUTRALISED ARMS -----------------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for name in ('p', 'pb'):
            for k in range(N_FOLDS):
                run_fold(name, k)

    fold_table = []
    for k in range(N_FOLDS):
        entry = {'fold': k,
                 'documents': len([c for c in codes if fold_of[c] == k]),
                 'fragments': len({r[1] for r in rows_all if fold_of[r[0]] == k}),
                 'targets': len([r for r in rows_all if fold_of[r[0]] == k]),
                 'positives': int(sum(r[4] for r in rows_all
                                      if fold_of[r[0]] == k))}
        entry['training_documents'] = len(codes) - entry['documents']
        entry['training_targets'] = len(rows_all) - entry['targets']
        for name in ARMS:
            entry[name] = arm_entries[name][k]
        entry['delta_b0_minus_pb'] = round(
            entry['b0']['positive_f1'] - entry['pb']['positive_f1'], 12)
        entry['delta_b0_minus_p'] = round(
            entry['b0']['positive_f1'] - entry['p']['positive_f1'], 12)
        entry['delta_p_minus_pb'] = round(
            entry['p']['positive_f1'] - entry['pb']['positive_f1'], 12)
        entry['predictions_disagreeing_p'] = int(sum(
            a != b for a, b in zip(arm_predictions['b0'][k],
                                   arm_predictions['p'][k])))
        entry['predictions_disagreeing_pb'] = int(sum(
            a != b for a, b in zip(arm_predictions['b0'][k],
                                   arm_predictions['pb'][k])))
        entry['predictions_disagreeing_p_vs_pb'] = int(sum(
            a != b for a, b in zip(arm_predictions['p'][k],
                                   arm_predictions['pb'][k])))
        fold_table.append(entry)

    pooled_series = {}
    clusters = [r[0] for r in rows_all]
    for name in ARMS:
        arr = np.full(len(rows_all), -1, dtype=np.int64)
        for k in range(N_FOLDS):
            arr[positions[k]] = np.asarray(arm_predictions[name][k], dtype=np.int64)
        require(int(arr.min()) >= 0, f'{name} left pooled positions unfilled')
        pooled_series[name] = arr

    pooled = {name: PREV['metrics']((rows_all[i][4], int(pooled_series[name][i]))
                                    for i in range(len(rows_all))) for name in ARMS}
    for name in ARMS:
        for cell in ('tp', 'fp', 'tn', 'fn'):
            require(pooled[name][cell] == sum(f[name][cell] for f in fold_table),
                    f'{name} pooled {cell} is not the fold sum (pooling misaligned)')

    # ---------- 6. CONFIDENCE (the published resampler, this card's pairs) --
    CW.COMPARISONS = COMPARISONS
    boot_cluster = CW.cluster_bootstrap(pooled_series, gold, clusters)
    boot_iid, iid_draws = CW.iid_bootstrap(pooled_series, gold)
    require(boot_cluster['per_arm']['b0'] == EXPECTED_B0_CLUSTER,
            'b0 cluster interval differs from t_e4f71aaa; resampler or '
            'predictions are not the published ones')

    verdicts = {}
    for high_name, low_name in COMPARISONS:
        key = f'{high_name}-{low_name}'
        low, high = boot_cluster['delta'][key]
        excludes = bool(high < 0.0 or low > 0.0)
        delta = round(pooled[high_name]['positive_f1']
                      - pooled[low_name]['positive_f1'], 12)
        verdicts[key] = {
            'interval': [low, high],
            'interval_excludes_zero': excludes,
            'pooled_delta': delta,
            'direction': ('higher arm first' if delta > 0 else
                          'higher variant first' if delta < 0 else 'tied'),
        }

    primary = verdicts['b0-pb']
    if primary['interval_excludes_zero']:
        primary_verdict = 'SURVIVES_PUNCTUATION_REMOVAL'
    else:
        primary_verdict = 'COLLAPSES_WITHOUT_PUNCTUATION'
    primary['verdict'] = primary_verdict
    verdicts['b0-p']['verdict'] = 'DESCRIPTIVE_ONLY'
    verdicts['p-pb']['verdict'] = 'DESCRIPTIVE_ONLY'

    print(json.dumps({
        'dataset': 'VUA All POS official train targets only; not official test or DeepMet',
        'question': 'With punctuation-only neighbour keys neutralised to <P>, does '
                    'removing the +-2 sentence barrier still change pooled out-of-fold '
                    'F1 by a document-cluster 95% CI that excludes zero?',
        'decision_rule_preregistered': DECISION_RULE,
        'secondary_rule': SECONDARY_RULE,
        'neutralisation_rule': NEUTRAL_RULE,
        'fold_rule': FOLD_RULE, 'folds': N_FOLDS,
        'fold_assignment': {'rule': FOLD_RULE, 'documents': len(codes),
                            'per_fold_document_counts': [f['documents']
                                                         for f in fold_table],
                            'targets_total': len(rows_all),
                            'positives_total': int(gold.sum())},
        'barrier_definition': BARRIER_DEFINITION,
        'premise_audit': premise,
        'arms': {
            'b0': 'Barrier on, neighbour keys as published (C:, L1:, L2:, R1:, R2: '
                  'with <BOS>/<EOS> outside the sentence). Reproduction arm.',
            'p': 'Barrier on, every punctuation-only neighbour surface replaced by '
                 '<P> under its own prefix; centre keys untouched.',
            'pb': 'Barrier off (neighbours read at the document token stream) with '
                  'the same <P> neutralisation; sentinels only at a document edge.',
        },
        'common_protocol': 'Identical rows, fold split, casefolded surface tokens, '
                           'DictVectorizer(sort=True) train-only vocabulary, '
                           'LogisticRegression (lbfgs, C=1, max_iter=1000, tol=1e-6, '
                           'random_state=0, class_weight=None), single thread, '
                           'ConvergenceWarning as error, positive iff logit > 0; arms '
                           'differ only in neighbour-key surfaces and the barrier.',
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
            'poslemma_balanced_pooled_confusion': gate_pooled,
            'poslemma_balanced_pooled_f1': gate_pooled_f1,
            'poslemma_balanced_fold_f1': [round(f['positive_f1'], 12)
                                          for f in gate_folds],
            'window1_68doc_pooled_confusion': gate_w1_pooled,
            'window1_68doc_pooled_f1': gate_w1_f1,
            'window1_68doc_fold_confusions': [
                {k: f[k] for k in ('tp', 'fp', 'tn', 'fn')} for f in gate_window1_folds],
            'window1_68doc_fold_f1': [round(f['positive_f1'], 12)
                                      for f in gate_window1_folds],
            'b0_pooled_confusion': b0_pooled_conf,
            'b0_pooled_f1': b0_pooled_f1,
            'b0_fold_f1': [round(arm_entries['b0'][k]['positive_f1'], 12)
                           for k in range(N_FOLDS)],
            'b0_cluster_interval': boot_cluster['per_arm']['b0'],
            'b0_reproduces_t_e4f71aaa': b0_reproduced,
            'b0_asserted_before_any_verdict': True,
            'premise_audit_before_any_arm_fit': True,
            'gate_phase_completed_before_new_arm_fits': True,
        },
        'fold_table': fold_table,
        'pooled_out_of_fold': {
            'targets': len(rows_all), 'positives': int(gold.sum()), **pooled,
            'delta_b0_minus_pb': round(pooled['b0']['positive_f1']
                                       - pooled['pb']['positive_f1'], 12),
            'delta_b0_minus_p': round(pooled['b0']['positive_f1']
                                      - pooled['p']['positive_f1'], 12),
            'delta_p_minus_pb': round(pooled['p']['positive_f1']
                                      - pooled['pb']['positive_f1'], 12),
        },
        'bootstrap': {
            'seed': BOOT_SEED, 'draws': BOOT_DRAWS,
            'unit': 'document (68 clusters), percentile 2.5/97.5',
            'note': 'Pooled out-of-fold predictions frozen before resampling; the '
                    't_e4f71aaa resampler is re-used unchanged, with this card"s '
                    'arm pairs, and its count-based versus row-concatenating '
                    'crosschecks run on every draw set.',
            'resampler_crosschecks': boot_cluster['resampler_crosschecks'],
            'b0_interval_matches_published': boot_cluster['per_arm']['b0'] == EXPECTED_B0_CLUSTER,
            'iid_per_target_secondary': {'draws': iid_draws, 'intervals': boot_iid},
            'cluster_per_arm': boot_cluster['per_arm'],
            'delta': boot_cluster['delta'],
        },
        'effect_diagnostics': {
            'predictions_disagreeing_p_pooled': int(
                (pooled_series['b0'] != pooled_series['p']).sum()),
            'predictions_disagreeing_pb_pooled': int(
                (pooled_series['b0'] != pooled_series['pb']).sum()),
            'predictions_disagreeing_p_vs_pb_pooled': int(
                (pooled_series['p'] != pooled_series['pb']).sum()),
            'folds_p_ahead_of_b0': sum(
                1 for f in fold_table if f['delta_b0_minus_p'] < 0),
            'folds_pb_ahead_of_b0': sum(
                1 for f in fold_table if f['delta_b0_minus_pb'] < 0),
            'per_fold_delta_signs_p': [
                '+' if f['delta_b0_minus_p'] > 0 else
                '-' if f['delta_b0_minus_p'] < 0 else '0' for f in fold_table],
            'per_fold_delta_signs_pb': [
                '+' if f['delta_b0_minus_pb'] > 0 else
                '-' if f['delta_b0_minus_pb'] < 0 else '0' for f in fold_table],
            'per_fold_delta_signs_p_vs_pb': [
                '+' if f['delta_p_minus_pb'] > 0 else
                '-' if f['delta_p_minus_pb'] < 0 else '0' for f in fold_table],
        },
        'model': {'parameters': CW.CTX['MODEL'], 'penalty': 'L2 (default)',
                  'threads': 1, 'decision': 'positive iff logit > 0',
                  'per_arm_per_fold': fit_info},
        'decision': {
            'primary_b0_minus_pb': {
                **primary,
                'rule': DECISION_RULE,
                'verdict_domain': 'closed set {SURVIVES_PUNCTUATION_REMOVAL, '
                                  'COLLAPSES_WITHOUT_PUNCTUATION, NOT_RUNNABLE}',
                'comparison': 'b0 - pb',
            },
            'secondary_b0_minus_p': {
                **verdicts['b0-p'],
                'rule': SECONDARY_RULE,
                'status': 'descriptive only; never decisive',
                'comparison': 'b0 - p',
            },
            'secondary_p_minus_pb_interaction': {
                **verdicts['p-pb'],
                'rule': SECONDARY_RULE,
                'status': 'descriptive only; never decisive',
                'comparison': 'p - pb (equals (b0 - pb) - (b0 - p))',
            },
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