#!/usr/bin/env python3
"""IR-04 rhetoric (t_0ffae3e6): does the sentinel cue or the crossing lexemes
carry the +-2 sentence-barrier effect?

Every rule, arm and constant in this docstring was fixed before the first fit of
the new arm. Nothing below was edited after a cross-validation number was seen.

QUESTION (one falsifiable question)
    t_d09b78f3 showed that the +-2 barrier effect survives removal of
    punctuation identity: with every punctuation-only neighbour key collapsed to
    one neutral key, (B0 - PB) = +0.00738 (68-document-cluster 95% CI
    [+0.00328, +0.01198]). Its own limits named the next gap: that surviving
    difference mixes two things -- the sentinel <BOS>/<EOS> acting as a
    positional cue that a slot lies outside the sentence, and the crossing
    lexemes themselves. This card adds one arm (A) that holds a neutral,
    non-positional key at every crossing slot and compares it with the two
    already published arms, R (barrier on, punctuation neutralised, sentinel at
    a crossing slot) and B (barrier off, same neutralisation, crossing lexeme at
    a crossing slot). Does either paired difference have a 68-document-cluster
    95% CI that excludes zero?

ARMS (three; R and B reproduce published cells exactly, A is the one new fit)
    R  = t_d09b78f3's (P): barrier ON, every neighbour key whose surface
         contains no alphanumeric character replaced by <P> under its own
         position prefix. At a crossing slot R holds <BOS>/<EOS>.
         Published: 2,515/1,783/8,529, F1 0.32785816712293053.
    A  = NEW ANCHOR: identical to R except that a SENTINEL at a crossing slot
         -- i.e. a slot where R reads <BOS>/<EOS> and the barrier-off stream
         reads a real token -- is replaced by <P> under the same prefix. Cue
         absent, lexeme absent. Centre keys and every non-crossing position,
         including the document-edge sentinels that survive under both barrier
         states, are untouched. Hence A differs from R at exactly the crossing
         positions and nowhere else.
    B  = t_d09b78f3's (PB): barrier OFF (neighbours read at the document token
         stream) with the same <P> neutralisation, so a crossing slot holds the
         real crossing lexeme, or <P> if that lexeme is punctuation-only.
         Published: 2,458/1,775/8,586, F1 0.3217909275381292.

    HONEST FRAMING OF A (fixed before the fit, repeated on the page): <P> is a
    neutral, non-positional key, not an absent key. It is also the key every
    in-sentence punctuation-only neighbour already carries. So (R - A) measures
    the sentinel's information at crossing slots PLUS whatever the <P> key
    itself provides inside sentences, and (B - A) measures the crossing lexeme's
    information net of that same <P> key. Neither is a pure decomposition of the
    sentinel into "positional cue" versus "identity". The arms keep the
    document-edge sentinels (positions where barrier-on and barrier-off agree on
    <BOS>/<EOS>); those are counted, not ablated, in all three arms.

PRE-REGISTERED, DECISIVE RULE (two paired decisions, one closed set)
    Delta1 = R - A  -> the sentinel slot's contribution (cue present vs a
                       neutral key, lexeme absent in both).
    Delta2 = B - A  -> the crossing lexeme's contribution (lexeme present vs a
                       neutral key, cue absent in both).
    Both are pooled out-of-fold F1 differences on the same frozen predictions,
    with the same paired document-cluster bootstrap as every previous card (the
    t_e4f71aaa resampler reused unchanged: 68 clusters, 2,000 draws, numpy
    default_rng seed 20261130, percentile 2.5/97.5), one COMMON resample table
    for all arms, so the paired differences share draws by construction.
    An interval "excludes zero" iff its low bound > 0 or its high bound < 0.
    Closed answer set, applied mechanically:
        SENTINEL_CARRIES  -- Delta1 excludes 0 and Delta2 contains 0.
        LEXEMES_CARRY     -- Delta2 excludes 0 and Delta1 contains 0.
        BOTH_CONTRIBUTE   -- both exclude 0 and have the same sign.
        NEITHER           -- both contain 0.
        NOT_RUNNABLE      -- a gate fails. Pre-registered coverage fallback: if
                             both intervals exclude 0 with OPPOSITE signs no
                             member of the closed set describes the outcome; the
                             card then returns NOT_RUNNABLE, prints both
                             intervals and says plainly that the failure is rule
                             coverage, not a build failure.
    The sign is always reported with the token. A negative Delta2 means the
    crossing lexemes were associated with LOWER F1 than the neutral key; it is
    still the lexeme term, and it is never relabelled or sign-flipped.
    No post-hoc arm swapping, no threshold search, no arm added after the first
    fit, no re-reading of the rule after seeing a number.

DESCRIPTIVE ONLY, NEVER DECISIVE
    R - B is the published total for these two arms and must equal the
    t_d09b78f3 interaction (P - PB). The card text expects 0.00738; that figure
    is (B0 - PB), a different pair. On the arms this card actually compares,
    R - B = 0.32785816712293053 - 0.3217909275381292 = 0.006067239585, which is
    the published (P - PB) and its CI [+0.002293, +0.010095]. This is stated
    BEFORE scoring and is not a correction made after seeing a result: the
    identity Delta1 - Delta2 = R - B is arithmetic and is reported as such.
    Fold signs, flip counts, iid intervals and the vocabulary sizes are likewise
    descriptive.

ORDER OF OPERATIONS (stated so the pre-registration is auditable)
    1. All five inputs hashed and asserted before parsing; split sizes and the
       full regression chain re-run and asserted (the same constants every card
       in this chain reproduces).
    2. The premise audit is computed from the feature dicts alone, with no fit:
       B0/R/B are rebuilt exactly as t_d09b78f3 built them, and the new arm A is
       built only from those dicts. The audit asserts that A differs from R at
       exactly the 19,676 crossing positions and nowhere else, and from B at
       exactly the 12,108 non-punctuation crossing positions, that centre keys
       are identical in all four arms, that every row still holds five keys, and
       that the sentence sequence is the published 12,122-sentence one.
    3. B0 is fitted on all five folds and asserted to reproduce t_d09b78f3
       (pooled 2,530/1,798/8,514, F1 0.32916991933385376, all five fold values,
       cluster interval 0.299917-0.357737) before any interval or verdict.
    4. R and B (= published P and PB) are fitted and asserted to reproduce that
       card exactly (cells, F1, all five fold values, and later their cluster
       intervals) -- still before the new arm is fitted.
    5. Only then is A fitted. No number from A is looked at before steps 1-4
       have passed.
    6. Bootstrap on the frozen pooled predictions; decision rule applied
       mechanically.

GATES (hard assertions before any new number)
    Five input digests: current.xml 0ac1a77c..., starter.zip 91331789...,
    train.zip af1bafe1..., 2553.zip (the pinned "baby.zip") 4897d00e...,
    gold.zip dabe7386... (gold hashed only, never parsed or scored). Split sizes
    57/75/58,702/8,697 and 11/15/13,909/2,347. Window1 509/179/11,383/1,838 with
    26,500 fit features. Lookup F1 0.453125. Plain poslemma F1
    0.41859070464767617. Balanced poslemma 7,996/11,279/50,288/3,048 at F1
    0.527458029618391 with per-fold 0.5270/0.5678/0.6011/0.4339/0.5558. The
    t_c3f63b53 window1 68-document baseline 2,489/1,699/8,555 at
    0.32681197478991597. Then B0, R and B cell-for-cell as above. A failed gate
    stops the card as NOT_RUNNABLE.

CONFIDENCE
    Pooled out-of-fold predictions are frozen first, then resampled by DOCUMENT
    with the t_e4f71aaa resampler itself (68 clusters, 2,000 draws, seed
    20261130), including its count-based versus row-concatenating crosschecks;
    an iid per-target bootstrap (1,000 draws) is secondary only and never
    decides. The B0, R and B per-arm intervals and the R-B delta interval are
    asserted equal to the published 6-decimal values, which is only possible if
    the resampler and the frozen predictions are the published ones.

Stdout is aggregate JSON only: premise/counts audit, fold table, pooled
out-of-fold confusions, intervals, decision audit, gates, input hashes and
library versions. No per-token rows, no corpus text.

Usage: python vua-sentinel68.py INPUT_DIR BABY_ZIP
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

    importlib by specification, never runpy: runpy hands back a copy of the
    globals, which would freeze the resampler's comparison list.
    """
    spec = importlib.util.spec_from_file_location(name, HERE / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


JA = load_chain('vua-joint-ablation68.py', 'chain_joint_ablation68')
CW = JA.CW
NW = JA.NW
PREV = CW.PREV
require = CW.require
neutralise = JA.neutralise
f1_from_counts = CW.f1_from_counts
GOLD_PIN = CW.GOLD_PIN

# ---- Pre-registered constants (fixed before the first fit) ------------------
N_FOLDS = 5
ARMS = ('r', 'a', 'b')
COMPARISONS = (('r', 'a'), ('b', 'a'), ('r', 'b'))
DECISION_RULE = (
    'Delta1 = R - A (sentinel slot: cue vs neutral key, lexeme absent in both) '
    'and Delta2 = B - A (crossing lexeme vs neutral key, cue absent in both). '
    'Both are pooled out-of-fold F1 differences with a paired 68-document '
    'cluster bootstrap (the published resampler: 2,000 draws, seed 20261130, '
    'percentile 2.5/97.5). Closed set: SENTINEL_CARRIES if Delta1 excludes 0 '
    'and Delta2 contains 0; LEXEMES_CARRY if Delta2 excludes 0 and Delta1 '
    'contains 0; BOTH_CONTRIBUTE if both exclude 0 with the same sign; NEITHER '
    'if both contain 0; NOT_RUNNABLE if a gate fails. Pre-registered coverage '
    'fallback: both excluding 0 with opposite signs matches no member and is '
    'reported as NOT_RUNNABLE, flagged as rule coverage, not a build failure. '
    'Two-sided; no post-hoc arm swapping; the sign is always reported and never '
    'relabelled.')
DESCRIPTIVE_RULE = (
    'R - B is the published total for these two arms (t_d09b78f3 P - PB, '
    '0.006067239585) and must equal Delta1 - Delta2 as an arithmetic identity. '
    'Fold signs, flip counts, iid intervals, vocabulary sizes and the identity '
    'are descriptive only and never decisive. The card text quotes 0.00738 for '
    'this total; that is (B0 - PB), a different pair, and the discrepancy is '
    'reported as arithmetic rather than repaired.')
ANCHOR_RULE = (
    'A holds the neutral key <P> at a crossing slot where R holds <BOS>/<EOS> '
    'and B holds the real crossing lexeme (or <P> if that lexeme is punctuation '
    'only). A is otherwise identical to R: centre keys, in-sentence neighbours '
    'and document-edge sentinels are untouched. <P> is neutral but present, so '
    'Delta1 measures the sentinel plus whatever <P> provides in-sentence and is '
    'not a pure sentinel decomposition.')
BARRIER_DEFINITION = CW.BARRIER_DEFINITION
FOLD_RULE = CW.FOLD_RULE
BOOT_SEED = CW.BOOT_SEED
BOOT_DRAWS = CW.BOOT_DRAWS
IID_DRAWS = CW.IID_DRAWS
NEUTRAL_RULE = JA.NEUTRAL_RULE if hasattr(JA, 'NEUTRAL_RULE') else ''

# ---- Frozen gate constants (every card in this chain reproduces these) ------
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

# ---- Frozen t_d09b78f3 cells this card must reproduce exactly ---------------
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

EXPECTED_R_POOLED = {'tp': 2515, 'fp': 1783, 'tn': 59784, 'fn': 8529,
                     'positive_f1': 0.32785816712293053}
EXPECTED_R_FOLDS = (
    (402, 209, 9308, 1293, 0.34865568083261056),
    (512, 234, 10694, 1662, 0.3506849315068493),
    (452, 140, 10022, 1712, 0.32801161103047893),
    (630, 952, 19040, 1925, 0.30456852791878175),
    (519, 248, 10720, 1937, 0.3220601923673596),
)
EXPECTED_R_CLUSTER = [0.298886, 0.356776]

EXPECTED_B_POOLED = {'tp': 2458, 'fp': 1775, 'tn': 59792, 'fn': 8586,
                     'positive_f1': 0.3217909275381292}
EXPECTED_B_FOLDS = (
    (400, 215, 9302, 1295, 0.3463203463203463),
    (494, 221, 10707, 1680, 0.3419868466597439),
    (453, 147, 10015, 1711, 0.32778581765557163),
    (621, 944, 19048, 1934, 0.30145631067961165),
    (490, 248, 10720, 1966, 0.3068252974326863),
)
EXPECTED_B_CLUSTER = [0.293787, 0.350207]

EXPECTED_RB_DELTA = [0.002293, 0.010095]
EXPECTED_PUBLISHED_TOTAL = 0.006067239585   # rounded 12 dp; t_d09b78f3 (P - PB)
CARD_QUOTED_TOTAL = 0.00738                 # actually (B0 - PB), stated up front

# ---- Frozen premise counts (t_d09b78f3, re-derived here not assumed) --------
EXPECTED_WINDOW2_NEIGHBOUR_KEYS = 290444
EXPECTED_CROSS_TOKENS = 19676
EXPECTED_CROSS_PUNCT = 7568
EXPECTED_CROSS_ROWS = 14546
EXPECTED_CROSS_UNCHANGED = 270768
EXPECTED_CROSS_FRAGMENT_EDGES = 50
EXPECTED_CROSS_SURVIVING_SENTINELS = 0
EXPECTED_A_REPLACED = 19676
EXPECTED_A_VS_B_DIFFER = 12108
EXPECTED_SENTENCES = 12122


def neutral_anchor(r_features, b_features):
    """Return (dict, replaced, sentinel_kept) for arm A, per row."""
    out = {}
    replaced = 0
    kept = 0
    for key, value in r_features.items():
        prefix, surface = key.split(':', 1)
        if prefix != 'C' and surface in ('<BOS>', '<EOS>'):
            b_surface = [k.split(':', 1)[1] for k in b_features
                         if k.startswith(prefix + ':')][0]
            if b_surface in ('<BOS>', '<EOS>'):
                out[key] = value          # document-edge sentinel, not a crossing
                kept += 1
            else:
                out[prefix + ':<P>'] = value   # crossing slot -> neutral key
                replaced += 1
        else:
            out[key] = value
    return out, replaced, kept


def main():
    from importlib.metadata import version

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('baby_zip', type=Path)
    args = cli.parse_args()

    # ---------- 0. INPUT DIGESTS, BEFORE ANY PARSE ---------------------------
    digests = {}
    for name in ('current.xml', 'starter.zip', 'train.zip', 'baby.zip'):
        path = args.baby_zip if name == 'baby.zip' else args.inputs / name
        digests[name] = PREV['digest'](path)
        require(digests[name] == JA.PINS[name], f'unrecognized input: {name}')
    digests['gold.zip'] = PREV['digest'](args.inputs / 'gold.zip')
    require(digests['gold.zip'] == GOLD_PIN, 'unrecognized input: gold.zip')
    require(digests['current.xml'].startswith('0ac1a77c')
            and digests['starter.zip'].startswith('91331789')
            and digests['train.zip'].startswith('af1bafe1')
            and digests['baby.zip'].startswith('4897d00e')
            and digests['gold.zip'].startswith('dabe7386'),
            'a pinned digest does not match its published prefix')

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
    require(len(annotated) == EXPECTED_SENTENCES, 'annotated pass sentence count changed')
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
    a_prefixes = Counter()
    a_surfaces = Counter()
    cross_surfaces = Counter()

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
        r = neutralise(b0)
        b = neutralise(pb_raw)
        a, replaced, kept = neutral_anchor(r, b)

        require(len(b0) == len(r) == len(b) == len(a) == 5,
                'an arm does not hold five keys on a row')
        prefixes = {'C', 'L1', 'L2', 'R1', 'R2'}
        for name, feats in (('b0', b0), ('r', r), ('b', b), ('a', a)):
            require({k.split(':', 1)[0] for k in feats} == prefixes,
                    f'{name} does not hold exactly the five position keys')
        centre = lambda feats: {k: v for k, v in feats.items() if k.startswith('C:')}
        require(centre(b0) == centre(r) == centre(b) == centre(a),
                'a centre key changed between arms')

        features_by_row[(frag, sent, offset)] = {'b0': b0, 'r': r, 'a': a, 'b': b}

        counts['rows'] += 1
        counts['neighbour_keys'] += sum(1 for k in b0 if k[0] in 'LR')
        counts['a_replaced'] += replaced
        counts['a_sentinel_kept'] += kept

        changed = 0
        punct_cross = 0
        r_a_diff = 0
        a_b_diff = 0
        for prefix, delta in (('L1', -1), ('L2', -2), ('R1', 1), ('R2', 2)):
            on_key = [k for k in b0 if k.startswith(prefix + ':')][0]
            off_key = [k for k in pb_raw if k.startswith(prefix + ':')][0]
            r_key = [k for k in r if k.startswith(prefix + ':')][0]
            a_key = [k for k in a if k.startswith(prefix + ':')][0]
            b_key = [k for k in b if k.startswith(prefix + ':')][0]
            on_surface = on_key.split(':', 1)[1]
            off_surface = off_key.split(':', 1)[1]

            if r_key != a_key:
                r_a_diff += 1
                require(on_surface in ('<BOS>', '<EOS>'),
                        'A differs from R at a non-sentinel position')
                require(off_surface not in ('<BOS>', '<EOS>'),
                        'A replaced a document-edge sentinel that is not a crossing')
                require(a_key.split(':', 1)[1] == '<P>', 'A did not use the neutral key')
                a_prefixes[prefix] += 1
                a_surfaces[on_surface] += 1
            if a_key != b_key:
                a_b_diff += 1
                require(on_key != off_key,
                        'A differs from B where the barrier ablation changed nothing')
                require(any(ch.isalnum() for ch in off_surface),
                        'A differs from B at a punctuation-only crossing')

            if on_key == off_key:
                counts['cross_unchanged'] += 1
                continue
            changed += 1
            require(on_surface in ('<BOS>', '<EOS>'),
                    'a non-sentinel neighbour changed without a crossing')
            if off_surface in ('<BOS>', '<EOS>'):
                counts['cross_surviving_sentinels'] += 1
                continue
            counts['cross_tokens'] += 1
            punct = not any(ch.isalnum() for ch in off_surface)
            counts['cross_punct'] += punct
            punct_cross += punct
            cross_surfaces[off_surface] += 1
            counts['cross_fragment_edges'] += stream[1][position + delta][0] != frag
        counts['cross_positions'] += changed
        if changed:
            counts['cross_rows'] += 1
        require(r_a_diff == changed,
                'A does not differ from R at exactly the crossing positions of a row')
        require(a_b_diff == changed - punct_cross,
                'A does not differ from B at exactly the non-punctuation crossings '
                'of a row')
        require(replaced == changed,
                'the anchor replaced a different number of slots than there are crossings')

    require(counts['neighbour_keys'] == 4 * counts['rows'],
            'window2 is not four neighbours per row')
    require(counts['neighbour_keys'] == EXPECTED_WINDOW2_NEIGHBOUR_KEYS,
            'neighbour key total differs from t_d09b78f3')
    require(counts['cross_tokens'] == EXPECTED_CROSS_TOKENS,
            'width-2 crossing token count differs from t_d09b78f3')
    require(counts['cross_punct'] == EXPECTED_CROSS_PUNCT,
            'width-2 punctuation-only crossing count differs from t_d09b78f3')
    require(counts['cross_rows'] == EXPECTED_CROSS_ROWS,
            'width-2 changed-row count differs from t_d09b78f3')
    require(counts['cross_unchanged'] == EXPECTED_CROSS_UNCHANGED,
            'width-2 unchanged-position count differs from t_d09b78f3')
    require(counts['cross_fragment_edges'] == EXPECTED_CROSS_FRAGMENT_EDGES,
            'width-2 fragment-edge crossing count differs from t_d09b78f3')
    require(counts['cross_surviving_sentinels'] == EXPECTED_CROSS_SURVIVING_SENTINELS,
            'a sentinel survived into the barrier-off arm')
    require(counts['cross_tokens'] + counts['cross_surviving_sentinels']
            + counts['cross_unchanged'] == 4 * counts['rows'],
            'width-2 position accounting does not close')
    require(counts['a_replaced'] == EXPECTED_A_REPLACED,
            'A did not replace exactly the published crossing count')
    require(sum(a_prefixes.values()) == EXPECTED_A_REPLACED,
            'A prefix breakdown does not sum to the crossing count')
    require(sum(a_surfaces.values()) == EXPECTED_A_REPLACED,
            'A sentinel-surface breakdown does not sum to the crossing count')
    require(EXPECTED_A_REPLACED - counts['cross_punct'] == EXPECTED_A_VS_B_DIFFER,
            'the published crossing arithmetic does not give 12,108')

    # row-level A-vs-B difference must equal the published non-punctuation count
    a_b_total = 0
    r_a_total = 0
    for key, feats in features_by_row.items():
        a_b_total += sum(1 for k in feats['a']
                         if k[0] in 'LR' and feats['a'][k] != feats['b'].get(k))
        r_a_total += sum(1 for k in feats['a']
                         if k[0] in 'LR' and feats['a'][k] != feats['r'].get(k))
    require(r_a_total == EXPECTED_A_REPLACED,
            'A versus R position total does not match the crossing count')
    require(a_b_total == EXPECTED_A_VS_B_DIFFER,
            'A versus B position total does not match the non-punctuation crossing count')

    def share(part, whole):
        return round(part / whole, 6) if whole else None

    premise = {
        'feature_scope': 'window2: five position-specific binary keys per row '
                         '(C: centre, L1:/L2: left, R1:/R2: right); arms differ '
                         'only in neighbour-key surfaces and in where neighbours '
                         'are read',
        'neutralisation_rule': NEUTRAL_RULE,
        'anchor_rule': ANCHOR_RULE,
        'barrier_definition': BARRIER_DEFINITION,
        'targets_total': counts['rows'],
        'window2_neighbour_keys_total': counts['neighbour_keys'],
        'keys_per_row_all_arms': 5,
        'centre_keys_untouched': True,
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
        'anchor_audit': {
            'definition': 'R with <P> at every crossing slot where R holds a '
                          'sentinel and B holds a real token; every other '
                          'position, including document-edge sentinels, is '
                          'copied from R',
            'slots_replaced': counts['a_replaced'],
            'rows_with_replacement': counts['cross_rows'],
            'row_share': share(counts['cross_rows'], counts['rows']),
            'by_prefix': dict(sorted(a_prefixes.items())),
            'by_sentinel_surface': dict(sorted(a_surfaces.items())),
            'document_edge_sentinels_kept': counts['a_sentinel_kept'],
            'differs_from_r_at': r_a_total,
            'differs_from_r_nowhere_else': True,
            'differs_from_b_at': a_b_total,
            'non_punctuation_crossings': counts['cross_tokens'] - counts['cross_punct'],
            'differs_from_b_nowhere_else': True,
        },
        'sentence_order': order_stats,
    }

    # ---------- 4. B0 FIRST, THEN R AND B, ASSERTED BEFORE ARM A ------------
    positions = {}
    arm_predictions = {name: {} for name in ('b0',) + ARMS}
    arm_entries = {name: {} for name in ('b0',) + ARMS}
    fit_info = {name: [] for name in ('b0',) + ARMS}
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
            'B0 pooled confusion does not reproduce t_d09b78f3')
    b0_pooled_f1 = CW.f1_from_counts(b0_pooled_conf['tp'], b0_pooled_conf['fp'],
                                     b0_pooled_conf['fn'])
    require(abs(b0_pooled_f1 - EXPECTED_B0_POOLED['positive_f1']) < 1e-12,
            'B0 pooled F1 does not reproduce t_d09b78f3 0.3292')
    for k, expected in zip(range(N_FOLDS), EXPECTED_B0_FOLDS):
        m = arm_entries['b0'][k]
        require((m['tp'], m['fp'], m['tn'], m['fn'], round(m['positive_f1'], 12))
                == (expected[0], expected[1], expected[2], expected[3],
                    round(expected[4], 12)),
                'B0 fold does not reproduce t_d09b78f3')

    # B0 cluster interval now, before any R/A/B fit or verdict.
    b0_series = np.full(len(rows_all), -1, dtype=np.int64)
    for k in range(N_FOLDS):
        b0_series[positions[k]] = np.asarray(arm_predictions['b0'][k], dtype=np.int64)
    require(int(b0_series.min()) >= 0, 'b0 left pooled positions unfilled')
    CW.COMPARISONS = ()
    boot_b0 = CW.cluster_bootstrap({'b0': b0_series}, gold, [r[0] for r in rows_all])
    require(boot_b0['per_arm']['b0'] == EXPECTED_B0_CLUSTER,
            'B0 cluster interval differs from t_d09b78f3; resampler or '
            'predictions are not the published ones')

    # R and B: the two published arms, reproduced before the new arm is fitted.
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for name in ('r', 'b'):
            for k in range(N_FOLDS):
                run_fold(name, k)

    for name, expected_pooled, expected_folds in (
            ('r', EXPECTED_R_POOLED, EXPECTED_R_FOLDS),
            ('b', EXPECTED_B_POOLED, EXPECTED_B_FOLDS)):
        conf = {cell: sum(arm_entries[name][k][cell] for k in range(N_FOLDS))
                for cell in ('tp', 'fp', 'tn', 'fn')}
        require(conf == {cell: expected_pooled[cell]
                         for cell in ('tp', 'fp', 'tn', 'fn')},
                f'{name} pooled confusion does not reproduce t_d09b78f3')
        f1 = CW.f1_from_counts(conf['tp'], conf['fp'], conf['fn'])
        require(abs(f1 - expected_pooled['positive_f1']) < 1e-12,
                f'{name} pooled F1 does not reproduce t_d09b78f3')
        for k, expected in zip(range(N_FOLDS), expected_folds):
            m = arm_entries[name][k]
            require((m['tp'], m['fp'], m['tn'], m['fn'], round(m['positive_f1'], 12))
                    == (expected[0], expected[1], expected[2], expected[3],
                        round(expected[4], 12)),
                    f'{name} fold does not reproduce t_d09b78f3')

    # ---------- 5. THE NEW ARM, FITTED ONLY NOW ------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for k in range(N_FOLDS):
            run_fold('a', k)

    # ---------- 6. FOLD TABLE AND POOLED SERIES ------------------------------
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
        for name in ('b0',) + ARMS:
            entry[name] = arm_entries[name][k]
        entry['delta_r_minus_a'] = round(
            entry['r']['positive_f1'] - entry['a']['positive_f1'], 12)
        entry['delta_b_minus_a'] = round(
            entry['b']['positive_f1'] - entry['a']['positive_f1'], 12)
        entry['delta_r_minus_b'] = round(
            entry['r']['positive_f1'] - entry['b']['positive_f1'], 12)
        entry['delta_b0_minus_a'] = round(
            entry['b0']['positive_f1'] - entry['a']['positive_f1'], 12)
        entry['predictions_disagreeing_r_a'] = int(sum(
            x != y for x, y in zip(arm_predictions['r'][k],
                                   arm_predictions['a'][k])))
        entry['predictions_disagreeing_b_a'] = int(sum(
            x != y for x, y in zip(arm_predictions['b'][k],
                                   arm_predictions['a'][k])))
        entry['predictions_disagreeing_r_b'] = int(sum(
            x != y for x, y in zip(arm_predictions['r'][k],
                                   arm_predictions['b'][k])))
        entry['predictions_disagreeing_b0_a'] = int(sum(
            x != y for x, y in zip(arm_predictions['b0'][k],
                                   arm_predictions['a'][k])))
        fold_table.append(entry)

    pooled_series = {}
    clusters = [r[0] for r in rows_all]
    for name in ('b0',) + ARMS:
        arr = np.full(len(rows_all), -1, dtype=np.int64)
        for k in range(N_FOLDS):
            arr[positions[k]] = np.asarray(arm_predictions[name][k], dtype=np.int64)
        require(int(arr.min()) >= 0, f'{name} left pooled positions unfilled')
        pooled_series[name] = arr

    pooled = {name: PREV['metrics']((rows_all[i][4], int(pooled_series[name][i]))
                                    for i in range(len(rows_all)))
              for name in ('b0',) + ARMS}
    for name in ('b0',) + ARMS:
        for cell in ('tp', 'fp', 'tn', 'fn'):
            require(pooled[name][cell] == sum(f[name][cell] for f in fold_table),
                    f'{name} pooled {cell} is not the fold sum (pooling misaligned)')

    # ---------- 7. CONFIDENCE (published resampler, this card's pairs) ------
    CW.COMPARISONS = COMPARISONS
    boot_cluster = CW.cluster_bootstrap(pooled_series, gold, clusters)
    boot_iid, iid_draws = CW.iid_bootstrap(pooled_series, gold)
    require(boot_cluster['per_arm']['b0'] == EXPECTED_B0_CLUSTER,
            'b0 cluster interval drifted once all arms were in the table')
    require(boot_cluster['per_arm']['r'] == EXPECTED_R_CLUSTER,
            'R cluster interval differs from t_d09b78f3')
    require(boot_cluster['per_arm']['b'] == EXPECTED_B_CLUSTER,
            'B cluster interval differs from t_d09b78f3')
    require(boot_cluster['delta']['r-b'] == EXPECTED_RB_DELTA,
            'R - B interval differs from the published t_d09b78f3 interaction')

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
            'sign': 'positive' if delta > 0 else 'negative' if delta < 0 else 'zero',
        }

    d1 = verdicts['r-a']
    d2 = verdicts['b-a']
    e1 = d1['interval_excludes_zero']
    e2 = d2['interval_excludes_zero']
    if not e1 and not e2:
        verdict = 'NEITHER'
        coverage = 'both intervals contain zero'
    elif e1 and not e2:
        verdict = 'SENTINEL_CARRIES'
        coverage = 'Delta1 excludes zero and Delta2 contains zero'
    elif e2 and not e1:
        verdict = 'LEXEMES_CARRY'
        coverage = 'Delta2 excludes zero and Delta1 contains zero'
    elif d1['sign'] == d2['sign']:
        verdict = 'BOTH_CONTRIBUTE'
        coverage = 'both intervals exclude zero with the same sign'
    else:
        verdict = 'NOT_RUNNABLE'
        coverage = ('both intervals exclude zero with opposite signs: no member '
                    'of the closed set covers this; reported as rule coverage, '
                    'not a build failure')

    published_total = round(pooled['r']['positive_f1'] - pooled['b']['positive_f1'], 12)
    identity_residual = round(d1['pooled_delta'] - d2['pooled_delta'], 12)
    require(abs(identity_residual - published_total) <= 1e-12,
            'Delta1 - Delta2 does not equal R - B; arithmetic identity broken')

    # ---------- 8. PUBLISH AGGREGATES ---------------------------------------
    print(json.dumps({
        'dataset': 'VUA All POS official train targets only; not official test or DeepMet',
        'question': 'With punctuation-only neighbour keys neutralised, does the '
                    'sentinel cue (R - A) or the crossing lexeme (B - A) carry '
                    'the +-2 sentence-barrier effect, by a 68-document-cluster '
                    '95% CI that excludes zero?',
        'decision_rule_preregistered': DECISION_RULE,
        'descriptive_rule': DESCRIPTIVE_RULE,
        'anchor_rule': ANCHOR_RULE,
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
            'r': 'Reproduction arm = t_d09b78f3 (P): barrier on, every '
                 'punctuation-only neighbour surface replaced by <P> under its '
                 'prefix; a crossing slot holds <BOS>/<EOS>.',
            'a': 'New anchor: identical to R except that a sentinel at a crossing '
                 'slot (R reads <BOS>/<EOS>, B reads a real token) is replaced by '
                 '<P> under the same prefix. Document-edge sentinels are kept.',
            'b': 'Reproduction arm = t_d09b78f3 (PB): barrier off (document token '
                 'stream) with the same <P> neutralisation; a crossing slot holds '
                 'the crossing lexeme, or <P> if punctuation-only.',
        },
        'common_protocol': 'Identical rows, fold split, casefolded surface tokens, '
                           'DictVectorizer(sort=True) train-only vocabulary, '
                           'LogisticRegression (lbfgs, C=1, max_iter=1000, tol=1e-6, '
                           'random_state=0, class_weight=None), single thread, '
                           'ConvergenceWarning as error, positive iff logit > 0; arms '
                           'differ only in neighbour-key surfaces and the barrier.',
        'gates': {
            'input_digests': digests,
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
            'b0_reproduces_t_d09b78f3': True,
            'r_reproduces_t_d09b78f3': True,
            'b_reproduces_t_d09b78f3': True,
            'published_cells_asserted_before_arm_a_fit': True,
            'premise_audit_before_any_arm_fit': True,
            'gate_phase_completed_before_new_arm_fits': True,
        },
        'fold_table': fold_table,
        'pooled_out_of_fold': {
            'targets': len(rows_all), 'positives': int(gold.sum()), **pooled,
            'delta_r_minus_a': d1['pooled_delta'],
            'delta_b_minus_a': d2['pooled_delta'],
            'delta_r_minus_b': published_total,
        },
        'bootstrap': {
            'seed': BOOT_SEED, 'draws': BOOT_DRAWS,
            'unit': 'document (68 clusters), percentile 2.5/97.5',
            'note': 'Pooled out-of-fold predictions frozen before resampling; the '
                    'published t_e4f71aaa resampler is re-used unchanged with this '
                    'card\'s arm pairs and its count-based versus row-concatenating '
                    'crosschecks run on every draw set.',
            'resampler_crosschecks': boot_cluster['resampler_crosschecks'],
            'b0_interval_matches_published': boot_cluster['per_arm']['b0'] == EXPECTED_B0_CLUSTER,
            'r_interval_matches_published': boot_cluster['per_arm']['r'] == EXPECTED_R_CLUSTER,
            'b_interval_matches_published': boot_cluster['per_arm']['b'] == EXPECTED_B_CLUSTER,
            'rb_delta_matches_published': boot_cluster['delta']['r-b'] == EXPECTED_RB_DELTA,
            'iid_per_target_secondary': {'draws': iid_draws, 'intervals': boot_iid},
            'cluster_per_arm': boot_cluster['per_arm'],
            'delta': boot_cluster['delta'],
        },
        'published_total_and_identity': {
            'r_minus_b_pooled': published_total,
            'delta1_minus_delta2': identity_residual,
            'identity_holds': identity_residual == published_total,
            'card_quoted_total': CARD_QUOTED_TOTAL,
            'note': 'R - B on the arms this card compares equals the published '
                    't_d09b78f3 (P - PB) 0.006067239585. The card text quotes '
                    '0.00738 for this total; that is (B0 - PB), a different pair. '
                    'Reported as arithmetic, never decisive.',
        },
        'effect_diagnostics': {
            'predictions_disagreeing_r_a_pooled': int(
                (pooled_series['r'] != pooled_series['a']).sum()),
            'predictions_disagreeing_b_a_pooled': int(
                (pooled_series['b'] != pooled_series['a']).sum()),
            'predictions_disagreeing_r_b_pooled': int(
                (pooled_series['r'] != pooled_series['b']).sum()),
            'predictions_disagreeing_b0_a_pooled': int(
                (pooled_series['b0'] != pooled_series['a']).sum()),
            'folds_r_ahead_of_a': sum(1 for f in fold_table if f['delta_r_minus_a'] > 0),
            'folds_b_ahead_of_a': sum(1 for f in fold_table if f['delta_b_minus_a'] > 0),
            'folds_r_ahead_of_b': sum(1 for f in fold_table if f['delta_r_minus_b'] > 0),
            'per_fold_delta_signs_r_minus_a': [
                '+' if f['delta_r_minus_a'] > 0 else
                '-' if f['delta_r_minus_a'] < 0 else '0' for f in fold_table],
            'per_fold_delta_signs_b_minus_a': [
                '+' if f['delta_b_minus_a'] > 0 else
                '-' if f['delta_b_minus_a'] < 0 else '0' for f in fold_table],
            'per_fold_delta_signs_r_minus_b': [
                '+' if f['delta_r_minus_b'] > 0 else
                '-' if f['delta_r_minus_b'] < 0 else '0' for f in fold_table],
        },
        'model': {'parameters': CW.CTX['MODEL'], 'penalty': 'L2 (default)',
                  'threads': 1, 'decision': 'positive iff logit > 0',
                  'per_arm_per_fold': {name: fit_info[name]
                                       for name in ('b0',) + ARMS}},
        'decision': {
            'verdict': verdict,
            'verdict_domain': 'closed set {SENTINEL_CARRIES, LEXEMES_CARRY, '
                              'BOTH_CONTRIBUTE, NEITHER, NOT_RUNNABLE}',
            'coverage': coverage,
            'delta1_r_minus_a': {**d1, 'comparison': 'r - a',
                                 'meaning': 'sentinel slot: cue vs neutral key, '
                                            'lexeme absent in both'},
            'delta2_b_minus_a': {**d2, 'comparison': 'b - a',
                                 'meaning': 'crossing lexeme vs neutral key, '
                                            'cue absent in both'},
            'descriptive_r_minus_b': {'interval': boot_cluster['delta']['r-b'],
                                      'pooled_delta': published_total,
                                      'status': 'descriptive only; never decisive'},
            'rule': DECISION_RULE,
        },
        'selection_discipline': {
            'holdout_used_for_selection': False,
            'parameter_tuned_on_out_of_fold_predictions': False,
            'arms_chosen_before_scoring': list(ARMS),
            'tuned_quantities': [],
        },
        'versions': {p: version(p) for p in
                     ('lxml', 'scikit-learn', 'numpy', 'scipy', 'threadpoolctl')},
        'input_sha256': digests,
        'input_note': 'current.xml, starter.zip, train.zip and the pinned '
                      '2553.zip (baby.zip) are hashed here before parsing and '
                      'again inside vua-neighbor-window.build(); gold.zip is '
                      'hashed and never parsed or scored.',
    }, indent=2))


if __name__ == '__main__':
    main()