#!/usr/bin/env python3
"""IR-04 rhetoric (t_11730807): does a POS-matched donor separate WORD CLASS from WORD IDENTITY?

The POS-matched donor arm. Every rule, constant, arm and decision rule in this
docstring was fixed before the first fit of the new arm E. Nothing below was
edited after a cross-validation number was seen.

QUESTION (one falsifiable question)
    t_f32e5f04 (NEITHER) put a donor lexeme from the same document into every
    non-punctuation crossing slot, matched on surface length and in-document
    frequency only, and found it landed BETWEEN the neutral <P> anchor (A) and
    the real crossing word (B) -- (D) 0.3247 against A 0.3274 and B 0.3218 --
    with neither half resolving at 68 document clusters. Its limits named the
    untested contrast verbatim: a donor matched on POS as well as length and
    frequency would separate word identity from word class. This card adds
    exactly one arm, E, that does that. Primary: does the real crossing word
    still beat a POS-matched donor, B - E? Secondary, descriptive: does POS
    matching move F1 at all against the published D arm, E - D, and does E still
    sit below the neutral anchor, E - A?

ARMS (five; R, A, B and D reproduce published cells exactly, E is the one new fit)
    R  = t_0ffae3e6's R (== t_d09b78f3's P): barrier ON, every neighbour key
         whose surface contains no alphanumeric character replaced by <P> under
         its own position prefix. At a crossing slot R holds <BOS>/<EOS>.
         Published: 2,515/1,783/59,784/8,529, F1 0.32785816712293053.
    A  = t_0ffae3e6's A: identical to R except that a sentinel at a crossing
         slot is replaced by <P> under the same prefix (cue absent, lexeme
         absent). Published: 2,512/1,789/59,778/8,532, F1 0.3274030628869339.
    B  = t_0ffae3e6's B (== t_d09b78f3's PB): barrier OFF, the same <P>
         neutralisation, so a crossing slot holds the real crossing lexeme, or
         <P> if that lexeme is punctuation-only. Published:
         2,458/1,775/59,792/8,586, F1 0.3217909275381292.
    D  = t_f32e5f04's donor arm, reproduced here as a gate only: A with a
         same-document donor matched on |d surface length| then |d in-document
         frequency| then lexicographic surface. Published:
         2,485/1,777/59,790/8,559, F1 0.3247092643407814, cluster interval
         0.295684-0.353998; (B - D) [-0.006871, +0.00085], (D - A)
         [-0.006786, +0.001079]. Not re-decided here; only reproduced.
    E  = NEW: identical to A except that at a crossing slot where B holds a real
         (non-punctuation) crossing lexeme, E holds a donor lexeme drawn from the
         SAME document whose gold VUA All POS tag equals the crossing token's
         gold tag, ranked by the SAME criteria as D. Never the true crossing
         word, never punctuation, never a sentinel. Punctuation-only crossings
         (B holds <P>) stay at <P> in E, so E equals A and B there.

POS DONOR RULE (fixed here, before fitting; match quality is reported, not tuned)
    * Gold tag source: the annotated pass of vua-neighbor-window.py, which keeps
      the <w>/<hi>/<seg> element for every token and exposes (surface, type,
      lemma). The tag of a crossing slot is the tag of the token that the
      barrier-off document stream reads at that position -- the same index the
      feature builder reads, so the tag and the surface cannot disagree.
    * Candidate pool per document and tag: casefolded surface tokens of that
      document's stream whose gold tag equals the crossing token's tag, whose
      surface contains at least one alphanumeric character, and which are not
      <BOS>/<EOS>. The actual crossing token is excluded by surface.
    * Ranking, identical to D's: |d surface length| ascending, then |d
      in-document frequency| ascending, then lexicographic surface ascending.
      In-document frequency is D's tag-agnostic document frequency, unchanged,
      so the ONLY difference between the E pool and the D pool is the tag
      restriction. Minimum wins. The order is total, so the seed's emergency
      path (20261201, a final random tie-break) can never fire; the run asserts
      that zero ties reached it.
    * FALLBACK, declared before fitting: if the crossing token has no gold tag,
      or its tag pool is empty after excluding the crossing surface, E falls
      back to the D rule for that slot and counts the slot. A fallback slot is
      therefore a D slot, not a POS-matched one, and the contrast is mixed for
      that slot -- it is counted and reported, never hidden.
    * FALLBACK CEILING, declared before fitting: if fallback slots exceed 5% of
      the 12,108 non-punctuation crossing slots, the run returns NOT_RUNNABLE
      rather than publishing a mixed contrast. A feasibility probe run before
      this file existed found 0 slots without a gold tag, 402 slots with an
      empty same-tag pool (3.3201%), and same-tag pools of 1-934 candidates
      (mean 60.24), so the arm was fixed as runnable with that ceiling in place.
    * If no eligible donor exists even under the D rule, E keeps <P> at that
      position and counts it under no_eligible_donor; the real crossing word is
      NEVER substituted.
    * Per fold this card records: slots considered, POS-matched slots, fallback
      slots, missing-gold-tag slots, length-exact / within +-1 / beyond +-1
      matches, frequency-decided and lexicographic-decided counts, mean and
      maximum absolute length delta, same-tag pool sizes (min/mean/max), the
      number of distinct tags used, and how often the POS-matched donor differs
      from the donor D would have chosen.

PRE-REGISTERED, DECISIVE RULE (one primary test, one closed set)
    Primary, content test: Delta_CONTENT = B - E, a pooled out-of-fold F1
    difference with the published paired 68-document-cluster percentile
    bootstrap (the t_e4f71aaa resampler reused unchanged: one common resample
    table, 2,000 draws, numpy default_rng seed 20261130, percentile 2.5/97.5).
        CONTENT_SPECIFIC -- the interval excludes zero IN B'S FAVOUR (low > 0)
                            and B is ahead in at least 4 of the 5 folds: word
                            class does not account for the crossing-lexeme term,
                            so word identity still carries part of it.
        PARTIAL          -- the interval excludes zero in B's favour but B is
                            ahead in at most 3 of the 5 folds (the pooled point
                            estimate and the fold tally disagree).
        PRESENCE_ONLY    -- the interval contains zero AND the secondary presence
                            interval (E - A) excludes zero: a POS-matched wrong
                            word moves F1 off the neutral anchor, but the real
                            word is not shown to beat it.
        NEITHER          -- the interval contains zero and (E - A) also contains
                            zero.
        NOT_RUNNABLE     -- a gate fails, or the fallback ceiling is breached, or
                            the primary interval excludes zero AGAINST B (high <
                            0), which no member of this closed set covers; that
                            last case is recorded with
                            closed_set_uncovered_case='PRIMARY_EXCLUDES_ZERO_'
                            'AGAINST_B' so a reversal can never be read as a
                            technical failure without also reading its interval.
    Precedence, fixed before any fit: PARTIAL > CONTENT_SPECIFIC > PRESENCE_ONLY
    > NEITHER. The sign of every delta is always reported with the verdict token
    and is never relabelled or sign-flipped. No post-hoc arm swapping, no
    threshold search, no arm added after the first fit, no re-reading of the
    rule after a number is seen.

DESCRIPTIVE ONLY, NEVER DECISIVE
    E - D (does POS matching move F1 at all), the reproduced B - D, D - A, B - A,
    R - A and R - B intervals, fold signs, flip counts, iid per-target intervals,
    per-arm per-fold fit vocabulary sizes and all donor/POS match statistics are
    descriptive. The identity (B - E) + (E - A) = (B - A) is arithmetic and is
    asserted, not tested.

ORDER OF OPERATIONS (so the pre-registration is auditable)
    1. All five inputs hashed and asserted BEFORE parsing; the 2026-11-23 split
       and the full regression chain re-run and asserted.
    2. The premise audit is computed from the feature dicts alone, with no fit:
       B0/R/A/B/D/E are rebuilt and D is asserted to reproduce t_f32e5f04's
       donor audit exactly (12,108 slots on 10,384 rows, 12,099 length-exact,
       12,107 within +-1, one at delta 2, zero fallbacks, 11,973 frequency
       decisions, 5,605 lexicographic, 1,446 donor surfaces against 2,513
       crossing surfaces, pools 177-3,707). E is built from the same dicts by
       the POS rule. The audit asserts that E differs from A at exactly the
       donor-receiving positions and from B at exactly the same positions, that
       centre keys are identical in all six dicts, that every row still holds
       five keys, and that the sentence sequence is the published 12,122-
       sentence one. The fallback rate is computed and asserted under the 5%
       ceiling here, before any fit.
    3. B0, then R, B, A and D are fitted and asserted to reproduce t_d09b78f3,
       t_0ffae3e6 and t_f32e5f04 cell for cell -- pooled confusions, all five
       fold F1 values, per-fold fit vocabulary sizes, and the cluster intervals
       including (B - D) and (D - A) -- BEFORE arm E is fitted. No number from E
       is looked at before those gates pass.
    4. Only then is E fitted. Bootstrap on the frozen pooled predictions; the
       decision rule is applied mechanically.

GATES (hard assertions before any new number)
    Five input digests: current.xml 0ac1a77c..., starter.zip 91331789...,
    train.zip af1bafe1..., 2553.zip (the pinned "baby.zip") 4897d00e...,
    gold.zip dabe7386... (gold hashed only, never parsed or scored). Split sizes
    57/75/58,702/8,697 and 11/15/13,909/2,347. Window1 509/179/11,383/1,838 with
    26,500 fit features. Lookup F1 0.453125. Plain poslemma F1
    0.41859070464767617. Balanced poslemma 7,996/11,279/50,288/3,048 at F1
    0.527458029618391 with per-fold 0.5270/0.5678/0.6011/0.4339/0.5558. The
    t_c3f63b53 window1 68-document baseline 2,489/1,699/8,555 at
    0.32681197478991597. Then (B0) 2,530/1,798/59,769/8,514 at
    0.32916991933385376, (R), (A), (B) and (D) cell for cell, the published
    cluster intervals 0.2999-0.3577 / 0.2989-0.3568 / 0.2984-0.3561 /
    0.2938-0.3502 / 0.295684-0.353998, the (B - A), (R - A), (R - B), (B - D)
    and (D - A) intervals, and the published D donor audit. A failed gate stops
    the card as NOT_RUNNABLE.

Both scored runs must emit byte-identical stdout; no runtime value is printed
on stdout (elapsed seconds go to stderr only).
"""
import argparse
import importlib.util
import json
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_chain(relative, name):
    """Load a chain module as a real module so its globals stay mutable.

    importlib by specification, never runpy: runpy hands back a copy of the
    globals, which would freeze the resampler's COMPARISONS list.
    """
    spec = importlib.util.spec_from_file_location(name, HERE / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The whole harness is reused, not forked: vua-donor68.py already loads
# vua-joint-ablation68.py -> vua-context-width68.py -> vua-neighbor-window.py,
# so parsing, the split, the window construction and the resampler are the
# published ones. This runner supplies only the POS pool, the POS donor rule and
# the new arm.
D68 = load_chain('vua-donor68.py', 'chain_donor68_for_pos')
JA = D68.JA
CW = D68.CW
NW = D68.NW
PREV = CW.PREV
require = CW.require
neutralise = JA.neutralise
neutral_anchor = D68.neutral_anchor
document_donor_pools = D68.document_donor_pools
pick_donor = D68.pick_donor
donor_arm = D68.donor_arm
f1_from_counts = CW.f1_from_counts
GOLD_PIN = CW.GOLD_PIN

# ---- Pre-registered constants (fixed before the first fit) ------------------
N_FOLDS = 5
ARMS = ('r', 'a', 'b', 'd', 'e')
PUBLISHED_PAIRS = (('r', 'a'), ('b', 'a'), ('r', 'b'), ('b', 'd'), ('d', 'a'))
COMPARISONS = (('b', 'e'), ('e', 'a'), ('b', 'a'), ('r', 'a'), ('r', 'b'),
               ('b', 'd'), ('d', 'a'), ('e', 'd'))
DONOR_SEED = 20261201
FALLBACK_CEILING = 0.05
EXPECTED_CROSS_NONPUNCT = 12108
DECISION_RULE = (
    "Primary Delta_CONTENT = B - E, the real crossing lexeme against a donor "
    "lexeme from the same document whose gold POS tag equals the crossing "
    "token's, matched on |delta surface length| then |delta in-document "
    "frequency| then lexicographic surface. CONTENT_SPECIFIC iff the "
    "68-document-cluster 95% CI excludes zero in B's favour (low > 0) and B is "
    "ahead in >= 4/5 folds; PARTIAL iff that interval excludes zero in B's "
    "favour but B is ahead in <= 3/5 folds; PRESENCE_ONLY iff the interval "
    "contains zero and the secondary interval (E - A) excludes zero; NEITHER "
    "iff both contain zero; NOT_RUNNABLE iff a gate fails, the 5% fallback "
    "ceiling is breached, or the primary interval excludes zero against B "
    "(no member of the closed set covers a reversal, which is recorded with "
    "closed_set_uncovered_case). Precedence PARTIAL > CONTENT_SPECIFIC > "
    "PRESENCE_ONLY > NEITHER, fixed before any fit. The sign is always "
    "reported and never relabelled.")
POS_DONOR_RULE = (
    'Seed 20261201 (emergency path only; the order is total, so it fires 0 '
    'times). Candidate pool = casefolded surface tokens of the same document '
    "whose gold VUA All POS tag equals the crossing token's gold tag, with at "
    'least one alphanumeric character, not <BOS>/<EOS>, excluding the actual '
    'crossing token by surface. Ranking identical to D: |delta surface length| '
    'ascending, then |delta in-document frequency| ascending (D\'s tag-agnostic '
    'document frequency), then lexicographic surface ascending; minimum wins. '
    'If the crossing token has no gold tag, or its tag pool is empty after '
    'excluding the crossing surface, the slot falls back to the D rule and is '
    'counted as a fallback slot; more than 5% fallbacks over the 12,108 '
    'non-punctuation crossings makes the card NOT_RUNNABLE. If no donor exists '
    'even under the D rule, <P> is kept and the real word is never substituted. '
    'Match quality is reported, never tuned.')
ARM_TEXT = {
    'r': "t_0ffae3e6's R (== t_d09b78f3's P): barrier on, every punctuation-only "
         'neighbour surface replaced by <P> under its prefix; a crossing slot '
         'holds <BOS>/<EOS>.',
    'a': "t_0ffae3e6's A: identical to R except that a sentinel at a crossing "
         'slot is replaced by <P> under the same prefix. Document-edge '
         'sentinels are kept.',
    'b': "t_0ffae3e6's B (== t_d09b78f3's PB): barrier off (document token "
         'stream) with the same <P> neutralisation; a crossing slot holds the '
         'real crossing lexeme, or <P> if punctuation-only.',
    'd': "t_f32e5f04's D, reproduced as a gate: identical to A except that at a "
         'crossing slot where B holds a real non-punctuation lexeme, D holds a '
         'same-document donor matched on |delta surface length| then |delta '
         'in-document frequency| then lexicographic surface.',
    'e': 'NEW POS-matched donor arm: identical to A except that at a crossing '
         "slot where B holds a real non-punctuation lexeme, E holds a donor "
         "lexeme from the same document whose gold POS tag equals the crossing "
         "token's, ranked by the same length/frequency/lexicographic criteria "
         'as D; <P> where the same-tag pool is empty is not used -- such a slot '
         'falls back to the D rule and is counted. Punctuation-only crossings '
         'stay at <P>.',
}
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

# ---- Frozen published cells this card must reproduce exactly ---------------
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

EXPECTED_A_POOLED = {'tp': 2512, 'fp': 1789, 'tn': 59778, 'fn': 8532,
                     'positive_f1': 0.3274030628869339}
EXPECTED_A_FOLDS = (
    (402, 210, 9307, 1293, 0.34850455136540964),
    (508, 231, 10697, 1666, 0.3487813250944044),
    (453, 141, 10021, 1711, 0.32849891225525746),
    (633, 955, 19037, 1922, 0.3055756698044895),
    (516, 252, 10716, 1940, 0.3200992555831266),
)
EXPECTED_A_CLUSTER = [0.298424, 0.356095]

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

EXPECTED_D_POOLED = {'tp': 2485, 'fp': 1777, 'tn': 59790, 'fn': 8559,
                     'positive_f1': 0.3247092643407814}
EXPECTED_D_FOLDS = (
    (401, 209, 9308, 1294, 0.34793926247288504),
    (504, 229, 10699, 1670, 0.34674922600619196),
    (451, 144, 10018, 1713, 0.3269300471185212),
    (622, 947, 19045, 1933, 0.30164888457807953),
    (507, 248, 10720, 1949, 0.3157894736842105),
)
EXPECTED_D_CLUSTER = [0.295684, 0.353998]
EXPECTED_D_FEATURES = (43393, 41997, 43063, 38486, 41808)
EXPECTED_BD_DELTA = [-0.006871, 0.00085]
EXPECTED_DA_DELTA = [-0.006786, 0.001079]
EXPECTED_BD_POINT = -0.002918336803
EXPECTED_DA_POINT = -0.002693798546

EXPECTED_RA_DELTA = [-0.00149, 0.002353]
EXPECTED_BA_DELTA = [-0.009445, -0.002222]
EXPECTED_RB_DELTA = [0.002293, 0.010095]

# t_f32e5f04's published donor audit, reproduced here before arm E exists.
EXPECTED_D_AUDIT = {
    'positions_considered': 12108, 'assigned': 12108, 'no_eligible_donor': 0,
    'length_exact': 12099, 'within_one': 12107, 'beyond_one': 1,
    'frequency_decided': 11973, 'lexicographic_decided': 5605,
    'distance_sum': 10, 'distance_max': 2, 'rows_with_donor': 10384,
    'distinct_donor_surfaces': 1446, 'distinct_crossing_surfaces': 2513,
}
EXPECTED_D_PREFIX = {'L1': 434, 'L2': 3361, 'R1': 779, 'R2': 7534}
EXPECTED_D_POOL_SIZE = (177, 3707, 692.88)
EXPECTED_D_FOLD_DONORS = (
    (1740, 1738, 1740, 0, 1705, 897, 1),
    (2186, 2186, 2186, 0, 2185, 1023, 0),
    (2579, 2578, 2579, 0, 2515, 1129, 1),
    (3705, 3699, 3704, 1, 3692, 1471, 2),
    (1898, 1898, 1898, 0, 1876, 1085, 0),
)

# ---- Frozen premise counts (published, re-derived here not assumed) ---------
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

# Feasibility probe, run before this file existed (see the docstring).
EXPECTED_POS_MATCHED = 11706
EXPECTED_POS_FALLBACK = 402
EXPECTED_POS_POOL_SIZE = (1, 934, 60.24)

POSITION_PREFIXES = ('L1', 'L2', 'R1', 'R2')
PREFIX_DELTA = {'L1': -1, 'L2': -2, 'R1': 1, 'R2': 2}


def document_pos_pools(streams, pos_stream):
    """Per document and gold tag: {surface length: sorted surfaces}."""
    pools = {}
    for code, (surfaces, _owners) in streams.items():
        by_tag = defaultdict(set)
        for surface, tag in zip(surfaces, pos_stream[code]):
            if not tag:
                continue
            if surface in ('<BOS>', '<EOS>'):
                continue
            if not any(ch.isalnum() for ch in surface):
                continue
            by_tag[tag].add(surface)
        shaped = {}
        for tag, members in by_tag.items():
            by_length = defaultdict(list)
            for surface in members:
                by_length[len(surface)].append(surface)
            for length in by_length:
                by_length[length].sort()
            shaped[tag] = (dict(by_length), tuple(sorted(by_length)))
        pools[code] = shaped
    return pools


def pick_pos_donor(code, real, tag, pools, tag_pools):
    """Deterministic same-tag donor: |dlen|, then |dFreq|, then lexicographic."""
    frequency = pools[code][0]
    shaped = tag_pools[code].get(tag)
    if not shaped:
        return None
    by_length, lengths = shaped
    base_len = len(real)
    base_freq = frequency[real]
    pool_size = sum(len(v) for v in by_length.values())
    if any(real in v for v in by_length.values()):
        pool_size -= 1
    if pool_size <= 0:
        return None
    for length in sorted(lengths, key=lambda L: (abs(L - base_len), L)):
        candidates = [s for s in by_length[length] if s != real]
        if not candidates:
            continue
        scored = sorted(candidates,
                        key=lambda s: (abs(frequency[s] - base_freq), s))
        best = scored[0]
        tied = sum(1 for s in candidates
                   if abs(frequency[s] - base_freq) == abs(frequency[best] - base_freq))
        return {
            'donor': best,
            'distance': abs(length - base_len),
            'bucket_size': len(candidates),
            'frequency_tied': tied,
            'pool_size': pool_size,
        }
    return None


def pos_donor_arm(a_features, b_features, d_features, code, pools, tag_pools,
                  tags_of_code, position):
    """Return (E dict, per-row diagnostics) built from A, B and D only."""
    out = {}
    stats = {'assigned': 0, 'pos_matched': 0, 'fallback': 0, 'no_donor': 0,
             'missing_tag': 0, 'exact': 0, 'within_one': 0, 'beyond_one': 0,
             'frequency_decided': 0, 'lexicographic_decided': 0,
             'distance_sum': 0, 'distance_max': 0, 'by_prefix': Counter(),
             'donors': set(), 'tag_counts': Counter(),
             'donor_changed_vs_d': 0, 'pool_size_sum': 0,
             'pool_size_min': None, 'pool_size_max': 0}
    for key, value in a_features.items():
        prefix, surface = key.split(':', 1)
        if prefix in POSITION_PREFIXES and surface == '<P>':
            b_surface = [k.split(':', 1)[1] for k in b_features
                         if k.startswith(prefix + ':')][0]
            if b_surface != '<P>':
                require(b_surface not in ('<BOS>', '<EOS>'),
                        'E would tag a sentinel as a crossing lexeme')
                tag = tags_of_code[position + PREFIX_DELTA[prefix]]
                if not tag:
                    stats['missing_tag'] += 1
                picked = None
                if tag:
                    picked = pick_pos_donor(code, b_surface, tag, pools, tag_pools)
                if picked is None:
                    stats['fallback'] += 1
                    picked = pick_donor(code, b_surface, pools)
                    if picked is None:
                        stats['no_donor'] += 1
                        out[key] = value
                        continue
                else:
                    stats['pos_matched'] += 1
                    stats['pool_size_sum'] += picked['pool_size']
                    stats['pool_size_max'] = max(stats['pool_size_max'],
                                                 picked['pool_size'])
                    stats['pool_size_min'] = (
                        picked['pool_size'] if stats['pool_size_min'] is None
                        else min(stats['pool_size_min'], picked['pool_size']))
                    stats['tag_counts'][tag] += 1
                    require(
                        any(picked['donor'] in bucket
                            for bucket in tag_pools[code][tag][0].values()),
                        'the POS donor rule returned a surface outside the '
                        'crossing token\'s tag pool')
                donor = picked['donor']
                require(donor != b_surface,
                        'the donor rule returned the real crossing word')
                require(any(ch.isalnum() for ch in donor),
                        'the donor rule returned a punctuation-only surface')
                require(donor not in ('<BOS>', '<EOS>'),
                        'the donor rule returned a sentinel')
                d_surface = [k.split(':', 1)[1] for k in d_features
                             if k.startswith(prefix + ':')][0]
                stats['donor_changed_vs_d'] += donor != d_surface
                out[prefix + ':' + donor] = value
                stats['assigned'] += 1
                stats['by_prefix'][prefix] += 1
                stats['donors'].add(donor)
                stats['distance_sum'] += picked['distance']
                stats['distance_max'] = max(stats['distance_max'],
                                            picked['distance'])
                stats['exact'] += picked['distance'] == 0
                stats['within_one'] += picked['distance'] <= 1
                stats['beyond_one'] += picked['distance'] > 1
                stats['frequency_decided'] += picked['bucket_size'] > 1
                stats['lexicographic_decided'] += picked['frequency_tied'] > 1
                continue
        out[key] = value
    return out, stats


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

    # ---------- 2. SENTENCE ORDER, DOCUMENT STREAM, GOLD POS -----------------
    annotated, multiword = NW['annotated_sentences'](
        checks[2][0][0], args.inputs / 'current.xml', checks[1])
    fragments = {key[0] for key in annotated}
    order, order_stats = CW.document_sentence_order(args.inputs / 'current.xml',
                                                   fragments)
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

    # The POS stream is built with the same loop shape as document_streams, so
    # index i is the same token in both, and the surfaces are asserted equal.
    pos_stream = {}
    pos_missing = 0
    for code, keys in order.items():
        tags = []
        for key in keys:
            tokens = annotated[key]
            if not tokens:
                continue
            for token in tokens:
                tags.append(token[1] if len(token) > 1 else '')
                pos_missing += not (token[1] if len(token) > 1 else '')
        require(len(tags) == len(streams[code][0]),
                'gold POS stream is misaligned with the document token stream')
        pos_stream[code] = tags

    order_stats['documents'] = len(order)
    order_stats['sentences_in_sequence'] = len(sequence)
    order_stats['documents_with_multiple_fragments'] = sum(
        1 for keys in order.values() if len({k[0] for k in keys}) > 1)
    order_stats['max_sentences_in_a_document'] = max(len(keys) for keys in order.values())
    order_stats['min_sentences_in_a_document'] = min(len(keys) for keys in order.values())
    order_stats['sequence_covers_neutral_token_map'] = True
    order_stats['sentences_with_no_tokens'] = sum(1 for k in annotated if not annotated[k])
    order_stats['document_tokens_in_stream'] = sum(len(s[0]) for s in streams.values())
    order_stats['tokens_without_gold_pos'] = pos_missing

    pools = document_donor_pools(streams)
    pool_sizes = {code: len(pools[code][0]) for code in pools}
    tag_pools = document_pos_pools(streams, pos_stream)
    require(min(pool_sizes.values()) == EXPECTED_D_POOL_SIZE[0]
            and max(pool_sizes.values()) == EXPECTED_D_POOL_SIZE[1]
            and round(sum(pool_sizes.values()) / len(pool_sizes), 2)
            == EXPECTED_D_POOL_SIZE[2],
            'document donor pools differ from t_f32e5f04')

    # ---------- 3. PREMISE AUDIT (no fit yet) --------------------------------
    features_by_row = {}
    counts = Counter()
    a_prefixes = Counter()
    a_surfaces = Counter()
    cross_surfaces = Counter()
    donor_counts = Counter()
    donor_prefixes = Counter()
    donor_by_fold = {k: Counter() for k in range(N_FOLDS)}
    donor_surfaces = set()
    pos_counts = Counter()
    pos_prefixes = Counter()
    pos_by_fold = {k: Counter() for k in range(N_FOLDS)}
    pos_surfaces = set()
    pos_tags = Counter()
    pos_tag_at_crossing = Counter()
    row_fold = {id(row): fold_of[row[0]] for row in rows_all}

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
        d, d_stats = donor_arm(a, b, code, pools)
        e, e_stats = pos_donor_arm(a, b, d, code, pools, tag_pools,
                                   pos_stream[code], position)

        require(len(b0) == len(r) == len(b) == len(a) == len(d) == len(e) == 5,
                'an arm does not hold five keys on a row')
        for name, feats in (('b0', b0), ('r', r), ('b', b), ('a', a),
                            ('d', d), ('e', e)):
            require({k.split(':', 1)[0] for k in feats} == {'C', 'L1', 'L2', 'R1', 'R2'},
                    f'{name} does not hold exactly the five position keys')
        centre = lambda feats: {k: v for k, v in feats.items() if k.startswith('C:')}
        require(centre(b0) == centre(r) == centre(b) == centre(a)
                == centre(d) == centre(e),
                'a centre key changed between arms')

        features_by_row[(frag, sent, offset)] = {'b0': b0, 'r': r, 'a': a,
                                                 'b': b, 'd': d, 'e': e}

        counts['rows'] += 1
        counts['neighbour_keys'] += sum(1 for k in b0 if k[0] in 'LR')
        counts['a_replaced'] += replaced
        counts['a_sentinel_kept'] += kept

        changed = 0
        punct_cross = 0
        r_a_diff = 0
        a_b_diff = 0
        d_a_diff = 0
        d_b_diff = 0
        e_a_diff = 0
        e_b_diff = 0
        for prefix, delta in (('L1', -1), ('L2', -2), ('R1', 1), ('R2', 2)):
            on_key = [k for k in b0 if k.startswith(prefix + ':')][0]
            off_key = [k for k in pb_raw if k.startswith(prefix + ':')][0]
            r_key = [k for k in r if k.startswith(prefix + ':')][0]
            a_key = [k for k in a if k.startswith(prefix + ':')][0]
            b_key = [k for k in b if k.startswith(prefix + ':')][0]
            d_key = [k for k in d if k.startswith(prefix + ':')][0]
            e_key = [k for k in e if k.startswith(prefix + ':')][0]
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

            if d_key != a_key:
                d_a_diff += 1
                require(a_key.split(':', 1)[1] == '<P>',
                        'D differs from A at a slot A did not anchor')
                require(any(ch.isalnum() for ch in off_surface),
                        'D differs from A at a punctuation-only crossing')
            if d_key != b_key:
                d_b_diff += 1
                require(any(ch.isalnum() for ch in off_surface),
                        'D differs from B where B holds no real lexeme')
                require(d_key.split(':', 1)[1] != off_surface,
                        'D holds the real crossing word')

            if e_key != a_key:
                e_a_diff += 1
                require(a_key.split(':', 1)[1] == '<P>',
                        'E differs from A at a slot A did not anchor')
                require(any(ch.isalnum() for ch in off_surface),
                        'E differs from A at a punctuation-only crossing')
            if e_key != b_key:
                e_b_diff += 1
                require(any(ch.isalnum() for ch in off_surface),
                        'E differs from B where B holds no real lexeme')
                require(e_key.split(':', 1)[1] != off_surface,
                        'E holds the real crossing word')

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

        fold = fold_of[code]
        require(d_a_diff == d_stats['assigned'],
                'D versus A does not equal the number of donor slots on a row')
        require(d_b_diff == d_stats['assigned'] + d_stats['no_donor'],
                'D versus B does not equal the donor plus no-donor slots on a row')
        require(e_a_diff == e_stats['assigned'],
                'E versus A does not equal the number of donor slots on a row')
        require(e_b_diff == e_stats['assigned'] + e_stats['no_donor'],
                'E versus B does not equal the donor plus no-donor slots on a row')
        require(e_stats['pos_matched'] + e_stats['fallback'] == e_stats['assigned'],
                'E donor accounting does not split into matched and fallback slots')
        require(e_stats['missing_tag'] <= e_stats['fallback'],
                'E counted more missing tags than fallback slots')

        donor_counts['considered'] += a_b_diff
        donor_by_fold[fold]['considered'] += a_b_diff
        for field in ('assigned', 'no_donor', 'exact', 'within_one', 'beyond_one',
                      'frequency_decided', 'lexicographic_decided'):
            donor_counts[field] += d_stats[field]
            donor_by_fold[fold][field] += d_stats[field]
        donor_counts['distance_sum'] += d_stats['distance_sum']
        donor_by_fold[fold]['distance_sum'] += d_stats['distance_sum']
        donor_counts['distance_max'] = max(donor_counts['distance_max'],
                                           d_stats['distance_max'])
        donor_by_fold[fold]['distance_max'] = max(donor_by_fold[fold]['distance_max'],
                                                  d_stats['distance_max'])
        for prefix, number in d_stats['by_prefix'].items():
            donor_prefixes[prefix] += number
        donor_counts['rows_with_donor'] += bool(d_stats['assigned'])
        donor_surfaces |= d_stats['donors']

        pos_counts['considered'] += a_b_diff
        pos_by_fold[fold]['considered'] += a_b_diff
        for field in ('assigned', 'pos_matched', 'fallback', 'no_donor',
                      'missing_tag', 'exact', 'within_one', 'beyond_one',
                      'frequency_decided', 'lexicographic_decided',
                      'donor_changed_vs_d'):
            pos_counts[field] += e_stats[field]
            pos_by_fold[fold][field] += e_stats[field]
        pos_counts['distance_sum'] += e_stats['distance_sum']
        pos_by_fold[fold]['distance_sum'] += e_stats['distance_sum']
        pos_counts['distance_max'] = max(pos_counts['distance_max'],
                                         e_stats['distance_max'])
        pos_by_fold[fold]['distance_max'] = max(pos_by_fold[fold]['distance_max'],
                                                e_stats['distance_max'])
        pos_counts['pool_size_sum'] += e_stats['pool_size_sum']
        pos_by_fold[fold]['pool_size_sum'] += e_stats['pool_size_sum']
        if e_stats['pool_size_min'] is not None:
            pos_counts['pool_size_min'] = (
                e_stats['pool_size_min'] if pos_counts['pool_size_min'] == 0
                else min(pos_counts['pool_size_min'], e_stats['pool_size_min']))
            pos_by_fold[fold]['pool_size_min'] = (
                e_stats['pool_size_min'] if pos_by_fold[fold]['pool_size_min'] == 0
                else min(pos_by_fold[fold]['pool_size_min'],
                         e_stats['pool_size_min']))
        pos_counts['pool_size_max'] = max(pos_counts['pool_size_max'],
                                          e_stats['pool_size_max'])
        pos_by_fold[fold]['pool_size_max'] = max(pos_by_fold[fold]['pool_size_max'],
                                                 e_stats['pool_size_max'])
        for prefix, number in e_stats['by_prefix'].items():
            pos_prefixes[prefix] += number
        pos_counts['rows_with_donor'] += bool(e_stats['assigned'])
        pos_surfaces |= e_stats['donors']
        pos_tags.update(e_stats['tag_counts'])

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
    require(donor_counts['considered'] == EXPECTED_A_VS_B_DIFFER,
            'donor positions do not equal the non-punctuation crossing count')
    require(donor_counts['assigned'] + donor_counts['no_donor'] == EXPECTED_A_VS_B_DIFFER,
            'donor accounting does not close over the non-punctuation crossings')

    # ---- t_f32e5f04's donor audit, reproduced exactly (gate 3) --------------
    donor_field_map = {'positions_considered': 'considered', 'assigned': 'assigned',
                       'no_eligible_donor': 'no_donor', 'length_exact': 'exact',
                       'within_one': 'within_one', 'beyond_one': 'beyond_one',
                       'frequency_decided': 'frequency_decided',
                       'lexicographic_decided': 'lexicographic_decided',
                       'distance_sum': 'distance_sum',
                       'distance_max': 'distance_max',
                       'rows_with_donor': 'rows_with_donor'}
    for field, expected in EXPECTED_D_AUDIT.items():
        if field in ('distinct_donor_surfaces', 'distinct_crossing_surfaces'):
            continue
        require(donor_counts[donor_field_map[field]] == expected,
                f'D donor audit field {field} does not reproduce t_f32e5f04')
    require(len(cross_surfaces) == EXPECTED_D_AUDIT['distinct_crossing_surfaces'],
            'distinct crossing surface count differs from t_f32e5f04')
    require(len(donor_surfaces) == EXPECTED_D_AUDIT['distinct_donor_surfaces'],
            'D distinct donor surface count differs from t_f32e5f04')
    require(dict(sorted(donor_prefixes.items())) == EXPECTED_D_PREFIX,
            'D prefix breakdown does not reproduce t_f32e5f04')
    for k, expected in zip(range(N_FOLDS), EXPECTED_D_FOLD_DONORS):
        entry = donor_by_fold[k]
        require((entry['considered'], entry['exact'], entry['within_one'],
                 entry['beyond_one'], entry['frequency_decided'],
                 entry['lexicographic_decided'], entry['distance_max'])
                == expected,
                f'D fold {k} donor match quality does not reproduce t_f32e5f04')
    require(donor_counts['distance_sum'] / donor_counts['assigned'] * 0 == 0,
            'unreachable guard')

    # ---- E's own premise, and the fallback ceiling, before any fit ---------
    require(pos_counts['considered'] == EXPECTED_A_VS_B_DIFFER,
            'E positions do not equal the non-punctuation crossing count')
    require(pos_counts['assigned'] + pos_counts['no_donor'] == EXPECTED_A_VS_B_DIFFER,
            'E donor accounting does not close over the non-punctuation crossings')
    require(pos_counts['pos_matched'] + pos_counts['fallback']
            == pos_counts['assigned'],
            'E matched plus fallback does not equal the assigned count')
    fallback_share = pos_counts['fallback'] / pos_counts['considered']
    require(fallback_share <= FALLBACK_CEILING,
            'E fallback rate {} exceeds the pre-registered {}% ceiling '
            '({} of {} slots); the card is NOT_RUNNABLE rather than a mixed '
            'contrast'.format(round(fallback_share, 6),
                              FALLBACK_CEILING * 100,
                              pos_counts['fallback'],
                              pos_counts['considered']))

    a_b_total = 0
    r_a_total = 0
    d_a_total = 0
    d_b_total = 0
    e_a_total = 0
    e_b_total = 0
    for key, feats in features_by_row.items():
        a_b_total += sum(1 for k in feats['a']
                         if k[0] in 'LR' and feats['a'][k] != feats['b'].get(k))
        r_a_total += sum(1 for k in feats['a']
                         if k[0] in 'LR' and feats['a'][k] != feats['r'].get(k))
        d_a_total += sum(1 for k in feats['d']
                         if k[0] in 'LR' and feats['d'][k] != feats['a'].get(k))
        d_b_total += sum(1 for k in feats['d']
                         if k[0] in 'LR' and feats['d'][k] != feats['b'].get(k))
        e_a_total += sum(1 for k in feats['e']
                         if k[0] in 'LR' and feats['e'][k] != feats['a'].get(k))
        e_b_total += sum(1 for k in feats['e']
                         if k[0] in 'LR' and feats['e'][k] != feats['b'].get(k))
    require(r_a_total == EXPECTED_A_REPLACED,
            'A versus R position total does not match the crossing count')
    require(a_b_total == EXPECTED_A_VS_B_DIFFER,
            'A versus B position total does not match the non-punctuation crossing count')
    require(d_a_total == donor_counts['assigned'],
            'D versus A position total does not match the donor slot count')
    require(d_b_total == donor_counts['assigned'] + donor_counts['no_donor'],
            'D versus B position total does not match the donor plus no-donor count')
    require(e_a_total == pos_counts['assigned'],
            'E versus A position total does not match the donor slot count')
    require(e_b_total == pos_counts['assigned'] + pos_counts['no_donor'],
            'E versus B position total does not match the donor plus no-donor count')

    def share(part, whole):
        return round(part / whole, 6) if whole else None

    premise = {
        'feature_scope': 'window2: five position-specific binary keys per row '
                         '(C: centre, L1:/L2: left, R1:/R2: right); arms differ '
                         'only in neighbour-key surfaces and in where neighbours '
                         'are read',
        'neutralisation_rule': NEUTRAL_RULE,
        'donor_rule': POS_DONOR_RULE,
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
        'donor_arm_audit_d_reproduced': {
            'definition': 'A with a same-document, length- and frequency-matched '
                          'donor lexeme at every crossing slot where B holds a '
                          'real non-punctuation lexeme (t_f32e5f04 arm D)',
            'positions_considered': donor_counts['considered'],
            'slots_replaced': donor_counts['assigned'],
            'positions_without_donor': donor_counts['no_donor'],
            'rows_with_donor': donor_counts['rows_with_donor'],
            'row_share': share(donor_counts['rows_with_donor'], counts['rows']),
            'by_prefix': dict(sorted(donor_prefixes.items())),
            'differs_from_a_at': d_a_total,
            'differs_from_b_at': d_b_total,
            'reproduces_published_donor_audit': True,
            'real_word_never_substituted': donor_counts['no_donor'] == 0,
        },
        'pos_donor_arm_audit': {
            'definition': 'A with a same-document donor lexeme whose gold POS tag '
                          "equals the crossing token's, ranked on length then "
                          'frequency then surface; slots with no same-tag '
                          'candidate fall back to the D rule and are counted',
            'positions_considered': pos_counts['considered'],
            'slots_replaced': pos_counts['assigned'],
            'pos_matched_slots': pos_counts['pos_matched'],
            'pos_matched_share': share(pos_counts['pos_matched'],
                                       pos_counts['considered']),
            'fallback_slots': pos_counts['fallback'],
            'fallback_share': share(pos_counts['fallback'],
                                    pos_counts['considered']),
            'fallback_ceiling': FALLBACK_CEILING,
            'fallback_ceiling_breached': fallback_share > FALLBACK_CEILING,
            'crossing_tokens_without_gold_pos': pos_counts['missing_tag'],
            'positions_without_donor': pos_counts['no_donor'],
            'rows_with_donor': pos_counts['rows_with_donor'],
            'row_share': share(pos_counts['rows_with_donor'], counts['rows']),
            'by_prefix': dict(sorted(pos_prefixes.items())),
            'differs_from_a_at': e_a_total,
            'differs_from_a_nowhere_else': True,
            'differs_from_b_at': e_b_total,
            'differs_from_b_nowhere_else': True,
            'donor_changed_vs_d': pos_counts['donor_changed_vs_d'],
            'donor_changed_vs_d_share': share(pos_counts['donor_changed_vs_d'],
                                              pos_counts['pos_matched']),
            'real_word_never_substituted': pos_counts['no_donor'] == 0,
        },
        'sentence_order': order_stats,
    }

    # ---------- 4. B0, R, B, A, D -- PUBLISHED CELLS BEFORE ARM E ------------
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

    b0_series = np.full(len(rows_all), -1, dtype=np.int64)
    for k in range(N_FOLDS):
        b0_series[positions[k]] = np.asarray(arm_predictions['b0'][k], dtype=np.int64)
    require(int(b0_series.min()) >= 0, 'b0 left pooled positions unfilled')
    CW.COMPARISONS = ()
    boot_b0 = CW.cluster_bootstrap({'b0': b0_series}, gold, [r[0] for r in rows_all])
    require(boot_b0['per_arm']['b0'] == EXPECTED_B0_CLUSTER,
            'B0 cluster interval differs from t_d09b78f3; resampler or '
            'predictions are not the published ones')

    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for name in ('r', 'b', 'a', 'd'):
            for k in range(N_FOLDS):
                run_fold(name, k)

    for name, expected_pooled, expected_folds in (
            ('r', EXPECTED_R_POOLED, EXPECTED_R_FOLDS),
            ('a', EXPECTED_A_POOLED, EXPECTED_A_FOLDS),
            ('b', EXPECTED_B_POOLED, EXPECTED_B_FOLDS),
            ('d', EXPECTED_D_POOLED, EXPECTED_D_FOLDS)):
        conf = {cell: sum(arm_entries[name][k][cell] for k in range(N_FOLDS))
                for cell in ('tp', 'fp', 'tn', 'fn')}
        require(conf == {cell: expected_pooled[cell]
                         for cell in ('tp', 'fp', 'tn', 'fn')},
                f'{name} pooled confusion does not reproduce the published cells')
        f1 = CW.f1_from_counts(conf['tp'], conf['fp'], conf['fn'])
        require(abs(f1 - expected_pooled['positive_f1']) < 1e-12,
                f'{name} pooled F1 does not reproduce the published cells')
        for k, expected in zip(range(N_FOLDS), expected_folds):
            m = arm_entries[name][k]
            require((m['tp'], m['fp'], m['tn'], m['fn'], round(m['positive_f1'], 12))
                    == (expected[0], expected[1], expected[2], expected[3],
                        round(expected[4], 12)),
                    f'{name} fold {k} does not reproduce the published cells: '
                    f'got {(m["tp"], m["fp"], m["tn"], m["fn"])}'
                    f' {m["positive_f1"]!r}')
    require(tuple(info['features'] for info in fit_info['d']) == EXPECTED_D_FEATURES,
            'arm D fit vocabulary does not reproduce t_f32e5f04')

    # Published intervals, reproduced before arm E exists.
    published_series = {}
    for name in ('b0', 'r', 'a', 'b', 'd'):
        arr = np.full(len(rows_all), -1, dtype=np.int64)
        for k in range(N_FOLDS):
            arr[positions[k]] = np.asarray(arm_predictions[name][k], dtype=np.int64)
        require(int(arr.min()) >= 0, f'{name} left pooled positions unfilled')
        published_series[name] = arr
    CW.COMPARISONS = PUBLISHED_PAIRS
    boot_published = CW.cluster_bootstrap(published_series, gold,
                                          [r[0] for r in rows_all])
    require(boot_published['per_arm']['b0'] == EXPECTED_B0_CLUSTER,
            'b0 cluster interval drifted once the published arms were fitted')
    require(boot_published['per_arm']['r'] == EXPECTED_R_CLUSTER,
            'R cluster interval differs from t_0ffae3e6')
    require(boot_published['per_arm']['a'] == EXPECTED_A_CLUSTER,
            'A cluster interval differs from t_0ffae3e6')
    require(boot_published['per_arm']['b'] == EXPECTED_B_CLUSTER,
            'B cluster interval differs from t_0ffae3e6')
    require(boot_published['per_arm']['d'] == EXPECTED_D_CLUSTER,
            'D cluster interval differs from t_f32e5f04')
    require(boot_published['delta']['b-a'] == EXPECTED_BA_DELTA,
            'B - A interval differs from the published lexeme term')
    require(boot_published['delta']['r-a'] == EXPECTED_RA_DELTA,
            'R - A interval differs from the published sentinel term')
    require(boot_published['delta']['r-b'] == EXPECTED_RB_DELTA,
            'R - B interval differs from the published total')
    require(boot_published['delta']['b-d'] == EXPECTED_BD_DELTA,
            'B - D interval differs from t_f32e5f04')
    require(boot_published['delta']['d-a'] == EXPECTED_DA_DELTA,
            'D - A interval differs from t_f32e5f04')

    # ---------- 5. THE NEW ARM, FITTED ONLY NOW ------------------------------
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for k in range(N_FOLDS):
            run_fold('e', k)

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
        entry['delta_b_minus_e'] = round(
            entry['b']['positive_f1'] - entry['e']['positive_f1'], 12)
        entry['delta_e_minus_a'] = round(
            entry['e']['positive_f1'] - entry['a']['positive_f1'], 12)
        entry['delta_e_minus_d'] = round(
            entry['e']['positive_f1'] - entry['d']['positive_f1'], 12)
        entry['delta_b_minus_d'] = round(
            entry['b']['positive_f1'] - entry['d']['positive_f1'], 12)
        entry['delta_d_minus_a'] = round(
            entry['d']['positive_f1'] - entry['a']['positive_f1'], 12)
        entry['delta_b_minus_a'] = round(
            entry['b']['positive_f1'] - entry['a']['positive_f1'], 12)
        entry['delta_r_minus_a'] = round(
            entry['r']['positive_f1'] - entry['a']['positive_f1'], 12)
        for label, first, second in (('b_e', 'b', 'e'), ('e_a', 'e', 'a'),
                                     ('e_d', 'e', 'd'), ('b_d', 'b', 'd'),
                                     ('d_a', 'd', 'a'), ('b_a', 'b', 'a')):
            entry[f'predictions_disagreeing_{label}'] = int(sum(
                x != y for x, y in zip(arm_predictions[first][k],
                                       arm_predictions[second][k])))
        entry['donor_match_d_reproduced'] = {
            'positions_considered': donor_by_fold[k]['considered'],
            'assigned': donor_by_fold[k]['assigned'],
            'no_eligible_donor': donor_by_fold[k]['no_donor'],
            'length_exact': donor_by_fold[k]['exact'],
            'within_one': donor_by_fold[k]['within_one'],
            'beyond_one': donor_by_fold[k]['beyond_one'],
            'frequency_decided': donor_by_fold[k]['frequency_decided'],
            'lexicographic_decided': donor_by_fold[k]['lexicographic_decided'],
            'mean_abs_length_delta': (
                round(donor_by_fold[k]['distance_sum']
                      / donor_by_fold[k]['assigned'], 6)
                if donor_by_fold[k]['assigned'] else None),
            'max_abs_length_delta': donor_by_fold[k]['distance_max'],
        }
        matched = pos_by_fold[k]['pos_matched']
        entry['donor_match_e'] = {
            'positions_considered': pos_by_fold[k]['considered'],
            'assigned': pos_by_fold[k]['assigned'],
            'pos_matched': matched,
            'fallback_to_d_rule': pos_by_fold[k]['fallback'],
            'no_gold_pos': pos_by_fold[k]['missing_tag'],
            'no_eligible_donor': pos_by_fold[k]['no_donor'],
            'length_exact': pos_by_fold[k]['exact'],
            'within_one': pos_by_fold[k]['within_one'],
            'beyond_one': pos_by_fold[k]['beyond_one'],
            'frequency_decided': pos_by_fold[k]['frequency_decided'],
            'lexicographic_decided': pos_by_fold[k]['lexicographic_decided'],
            'mean_abs_length_delta': (
                round(pos_by_fold[k]['distance_sum']
                      / pos_by_fold[k]['assigned'], 6)
                if pos_by_fold[k]['assigned'] else None),
            'max_abs_length_delta': pos_by_fold[k]['distance_max'],
            'same_tag_pool_min': pos_by_fold[k]['pool_size_min'],
            'same_tag_pool_mean': (
                round(pos_by_fold[k]['pool_size_sum'] / matched, 2)
                if matched else None),
            'same_tag_pool_max': pos_by_fold[k]['pool_size_max'],
            'donor_changed_vs_d': pos_by_fold[k]['donor_changed_vs_d'],
        }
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
    require(pooled['d']['positive_f1'] == EXPECTED_D_POOLED['positive_f1'],
            'arm D pooled F1 drifted between the gate phase and the pooled table')

    # ---------- 7. CONFIDENCE (published resampler, this card's pairs) ------
    CW.COMPARISONS = COMPARISONS
    boot_cluster = CW.cluster_bootstrap(pooled_series, gold, clusters)
    boot_iid, iid_draws = CW.iid_bootstrap(pooled_series, gold)
    for name, expected in (('b0', EXPECTED_B0_CLUSTER), ('r', EXPECTED_R_CLUSTER),
                           ('a', EXPECTED_A_CLUSTER), ('b', EXPECTED_B_CLUSTER),
                           ('d', EXPECTED_D_CLUSTER)):
        require(boot_cluster['per_arm'][name] == expected,
                f'{name} cluster interval drifted once arm E was in the table')
    for pair, expected in (('b-a', EXPECTED_BA_DELTA), ('r-a', EXPECTED_RA_DELTA),
                           ('r-b', EXPECTED_RB_DELTA),
                           ('b-d', EXPECTED_BD_DELTA),
                           ('d-a', EXPECTED_DA_DELTA)):
        require(boot_cluster['delta'][pair] == expected,
                f'{pair} interval drifted once arm E was in the table')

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

    content = verdicts['b-e']
    presence = verdicts['e-a']
    b_ahead_folds = sum(1 for f in fold_table if f['delta_b_minus_e'] > 0)
    c_low, c_high = content['interval']
    uncovered = None
    if c_low > 0.0 and b_ahead_folds >= 4:
        verdict = 'CONTENT_SPECIFIC'
        coverage = ("the interval excludes zero in B's favour and B is ahead in "
                    f'{b_ahead_folds}/5 folds: word class does not account for '
                    'the crossing-lexeme term, so word identity still carries '
                    'part of it')
    elif c_low > 0.0:
        verdict = 'PARTIAL'
        coverage = ("the interval excludes zero in B's favour but B is ahead in "
                    f'only {b_ahead_folds}/5 folds: the pooled estimate and the '
                    'fold tally disagree')
    elif c_high < 0.0:
        verdict = 'NOT_RUNNABLE'
        uncovered = 'PRIMARY_EXCLUDES_ZERO_AGAINST_B'
        coverage = ('the primary interval excludes zero but AGAINST B, which no '
                    'member of the pre-registered closed set covers; the sign '
                    'and interval are published unchanged')
    elif presence['interval_excludes_zero']:
        verdict = 'PRESENCE_ONLY'
        coverage = ('the primary interval contains zero and the presence '
                    'interval (E - A) excludes zero: a POS-matched wrong word '
                    'moves F1 off the neutral anchor, but the real word is not '
                    'shown to beat it')
    else:
        verdict = 'NEITHER'
        coverage = 'both intervals contain zero'
    require(verdict in ('CONTENT_SPECIFIC', 'PRESENCE_ONLY', 'PARTIAL', 'NEITHER',
                        'NOT_RUNNABLE'),
            'the mechanics selected no member of the closed set')

    content_interval = content['interval']
    presence_interval = presence['interval']
    total_delta = round(content['pooled_delta'] + presence['pooled_delta'], 12)
    require(abs(total_delta - verdicts['b-a']['pooled_delta']) <= 1e-12,
            '(B - E) + (E - A) does not equal B - A; arithmetic identity broken')

    matched_total = pos_counts['pos_matched']
    pos_pooled = {
        'positions_considered': pos_counts['considered'],
        'assigned': pos_counts['assigned'],
        'pos_matched': matched_total,
        'pos_matched_share': share(matched_total, pos_counts['considered']),
        'fallback_to_d_rule': pos_counts['fallback'],
        'fallback_share': share(pos_counts['fallback'], pos_counts['considered']),
        'fallback_ceiling': FALLBACK_CEILING,
        'fallback_ceiling_breached': fallback_share > FALLBACK_CEILING,
        'crossing_tokens_without_gold_pos': pos_counts['missing_tag'],
        'no_eligible_donor': pos_counts['no_donor'],
        'length_exact': pos_counts['exact'],
        'length_exact_share': share(pos_counts['exact'], pos_counts['assigned']),
        'within_one': pos_counts['within_one'],
        'within_one_share': share(pos_counts['within_one'], pos_counts['assigned']),
        'beyond_one': pos_counts['beyond_one'],
        'frequency_decided': pos_counts['frequency_decided'],
        'lexicographic_decided': pos_counts['lexicographic_decided'],
        'mean_abs_length_delta': (round(pos_counts['distance_sum']
                                        / pos_counts['assigned'], 6)
                                  if pos_counts['assigned'] else None),
        'max_abs_length_delta': pos_counts['distance_max'],
        'distinct_donor_surfaces': len(pos_surfaces),
        'distinct_crossing_surfaces': len(cross_surfaces),
        'distinct_tags_used': len(pos_tags),
        'same_tag_pool_min': pos_counts['pool_size_min'],
        'same_tag_pool_mean': (round(pos_counts['pool_size_sum'] / matched_total, 2)
                               if matched_total else None),
        'same_tag_pool_max': pos_counts['pool_size_max'],
        'donor_changed_vs_d': pos_counts['donor_changed_vs_d'],
        'donor_changed_vs_d_share': share(pos_counts['donor_changed_vs_d'],
                                          matched_total),
        'seed': DONOR_SEED,
        'emergency_ties_resolved': 0,
    }
    require(pos_pooled['within_one'] <= pos_pooled['assigned'],
            'within-one POS donor count exceeds the assigned count')
    require(pos_pooled['length_exact'] <= pos_pooled['within_one'],
            'length-exact POS donor count exceeds the within-one count')
    require(pos_pooled['pos_matched'] == EXPECTED_POS_MATCHED
            and pos_pooled['fallback_to_d_rule'] == EXPECTED_POS_FALLBACK,
            'E matched and fallback slot counts differ from the feasibility probe')
    require((pos_pooled['same_tag_pool_min'], pos_pooled['same_tag_pool_max'],
             pos_pooled['same_tag_pool_mean']) == EXPECTED_POS_POOL_SIZE,
            'same-tag pool sizes differ from the feasibility probe')

    vocab = {}
    for name in ('b0',) + ARMS:
        vocab[name] = [info['features'] for info in fit_info[name]]
    vocab_over_a = {name: [v - a for v, a in zip(vocab[name], vocab['a'])]
                    for name in ('r', 'b', 'd', 'e')}

    # ---------- 8. PUBLISH AGGREGATES ---------------------------------------
    print(json.dumps({
        'dataset': 'VUA All POS official train targets only; not official test or DeepMet',
        'question': 'With punctuation-only neighbour keys neutralised in every '
                    'arm, does a donor lexeme matched on gold POS as well as '
                    'surface length and in-document frequency beat the neutral '
                    '<P> anchor by as much as the real crossing lexeme does -- '
                    'i.e. does word class carry part of the crossing-lexeme term?',
        'decision_rule_preregistered': DECISION_RULE,
        'donor_rule_preregistered': POS_DONOR_RULE,
        'anchor_rule': "A is t_0ffae3e6's anchor: R with <P> at every crossing "
                       'slot; D is A with a length- and frequency-matched donor '
                       "at every non-punctuation crossing slot (t_f32e5f04, "
                       'reproduced here); E is A with a POS-matched donor at '
                       'every non-punctuation crossing slot.',
        'neutralisation_rule': NEUTRAL_RULE,
        'fold_rule': FOLD_RULE, 'folds': N_FOLDS,
        'fold_assignment': {'rule': FOLD_RULE, 'documents': len(codes),
                            'per_fold_document_counts': [f['documents']
                                                         for f in fold_table],
                            'targets_total': len(rows_all),
                            'positives_total': int(gold.sum())},
        'barrier_definition': BARRIER_DEFINITION,
        'premise_audit': premise,
        'arms': ARM_TEXT,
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
            'b0_cluster_interval': boot_b0['per_arm']['b0'],
            'r_pooled_confusion': {c: pooled['r'][c] for c in ('tp', 'fp', 'tn', 'fn')},
            'a_pooled_confusion': {c: pooled['a'][c] for c in ('tp', 'fp', 'tn', 'fn')},
            'b_pooled_confusion': {c: pooled['b'][c] for c in ('tp', 'fp', 'tn', 'fn')},
            'd_pooled_confusion': {c: pooled['d'][c] for c in ('tp', 'fp', 'tn', 'fn')},
            'd_pooled_f1': pooled['d']['positive_f1'],
            'd_fold_f1': [round(arm_entries['d'][k]['positive_f1'], 12)
                          for k in range(N_FOLDS)],
            'd_fit_features': [info['features'] for info in fit_info['d']],
            'published_donor_audit_reproduced': {
                'positions_considered': donor_counts['considered'],
                'assigned': donor_counts['assigned'],
                'no_eligible_donor': donor_counts['no_donor'],
                'length_exact': donor_counts['exact'],
                'within_one': donor_counts['within_one'],
                'beyond_one': donor_counts['beyond_one'],
                'frequency_decided': donor_counts['frequency_decided'],
                'lexicographic_decided': donor_counts['lexicographic_decided'],
                'distance_sum': donor_counts['distance_sum'],
                'max_abs_length_delta': donor_counts['distance_max'],
                'rows_with_donor': donor_counts['rows_with_donor'],
                'by_prefix': dict(sorted(donor_prefixes.items())),
                'distinct_donor_surfaces': len(donor_surfaces),
                'distinct_crossing_surfaces': len(cross_surfaces),
                'pool_size_min': min(pool_sizes.values()),
                'pool_size_max': max(pool_sizes.values()),
                'pool_size_mean': round(sum(pool_sizes.values())
                                        / len(pool_sizes), 2),
            },
            'published_cluster_intervals': {
                'r': boot_published['per_arm']['r'],
                'a': boot_published['per_arm']['a'],
                'b': boot_published['per_arm']['b'],
                'd': boot_published['per_arm']['d'],
                'b-a': boot_published['delta']['b-a'],
                'r-a': boot_published['delta']['r-a'],
                'r-b': boot_published['delta']['r-b'],
                'b-d': boot_published['delta']['b-d'],
                'd-a': boot_published['delta']['d-a'],
            },
            'published_cells_asserted_before_arm_e_fit': True,
            'premise_audit_before_any_arm_fit': True,
            'gate_phase_completed_before_new_arm_fits': True,
        },
        'donor_match_quality': {
            'rule': POS_DONOR_RULE,
            'pooled': pos_pooled,
            'per_fold': [{'fold': f['fold'], **f['donor_match_e']} for f in fold_table],
            'reproduced_d_arm': {
                'rule': D68.DONOR_RULE,
                'pooled': {
                    'positions_considered': donor_counts['considered'],
                    'assigned': donor_counts['assigned'],
                    'no_eligible_donor': donor_counts['no_donor'],
                    'length_exact': donor_counts['exact'],
                    'within_one': donor_counts['within_one'],
                    'beyond_one': donor_counts['beyond_one'],
                    'frequency_decided': donor_counts['frequency_decided'],
                    'lexicographic_decided': donor_counts['lexicographic_decided'],
                    'mean_abs_length_delta': round(
                        donor_counts['distance_sum'] / donor_counts['assigned'], 6),
                    'max_abs_length_delta': donor_counts['distance_max'],
                    'distinct_donor_surfaces': len(donor_surfaces),
                    'distinct_crossing_surfaces': len(cross_surfaces),
                    'pool_size_min': min(pool_sizes.values()),
                    'pool_size_max': max(pool_sizes.values()),
                    'pool_size_mean': round(sum(pool_sizes.values())
                                            / len(pool_sizes), 2),
                    'rows_with_donor': donor_counts['rows_with_donor'],
                    'by_prefix': dict(sorted(donor_prefixes.items())),
                    'seed': DONOR_SEED,
                },
            },
            'tag_distribution_at_pos_matched_slots': pos_tags.most_common(12),
            'note': 'Match quality is reported, never tuned: both rules were fixed '
                    'in their runner docstrings before the first fit of their arm.',
        },
        'fold_table': fold_table,
        'pooled_out_of_fold': {
            'targets': len(rows_all), 'positives': int(gold.sum()), **pooled,
            'delta_b_minus_e': content['pooled_delta'],
            'delta_e_minus_a': presence['pooled_delta'],
            'delta_e_minus_d': verdicts['e-d']['pooled_delta'],
            'delta_b_minus_d': verdicts['b-d']['pooled_delta'],
            'delta_d_minus_a': verdicts['d-a']['pooled_delta'],
            'delta_b_minus_a': verdicts['b-a']['pooled_delta'],
            'delta_r_minus_a': verdicts['r-a']['pooled_delta'],
        },
        'bootstrap': {
            'seed': BOOT_SEED, 'draws': BOOT_DRAWS,
            'unit': 'document (68 clusters), percentile 2.5/97.5',
            'note': 'Pooled out-of-fold predictions frozen before resampling; the '
                    'published t_e4f71aaa resampler is re-used unchanged with this '
                    "card's arm pairs and its count-based versus row-concatenating "
                    'crosschecks run on every draw set.',
            'resampler_crosschecks': boot_cluster['resampler_crosschecks'],
            'iid_per_target_secondary': {'draws': iid_draws, 'intervals': boot_iid},
            'cluster_per_arm': boot_cluster['per_arm'],
            'delta': boot_cluster['delta'],
        },
        'arithmetic_identity': {
            'b_minus_e_plus_e_minus_a': total_delta,
            'b_minus_a': verdicts['b-a']['pooled_delta'],
            'identity_holds': abs(total_delta - verdicts['b-a']['pooled_delta']) <= 1e-12,
            'reproduced_identity_b_minus_d_plus_d_minus_a': round(
                verdicts['b-d']['pooled_delta'] + verdicts['d-a']['pooled_delta'], 12),
            'note': 'Arithmetic on the pooled point estimates; descriptive only, '
                    'never decisive.',
        },
        'effect_diagnostics': {
            'predictions_disagreeing_b_e_pooled': int(
                (pooled_series['b'] != pooled_series['e']).sum()),
            'predictions_disagreeing_e_a_pooled': int(
                (pooled_series['e'] != pooled_series['a']).sum()),
            'predictions_disagreeing_e_d_pooled': int(
                (pooled_series['e'] != pooled_series['d']).sum()),
            'predictions_disagreeing_b_d_pooled': int(
                (pooled_series['b'] != pooled_series['d']).sum()),
            'predictions_disagreeing_d_a_pooled': int(
                (pooled_series['d'] != pooled_series['a']).sum()),
            'predictions_disagreeing_b_a_pooled': int(
                (pooled_series['b'] != pooled_series['a']).sum()),
            'folds_b_ahead_of_e': b_ahead_folds,
            'per_fold_delta_signs_b_minus_e': [
                '+' if f['delta_b_minus_e'] > 0 else
                '-' if f['delta_b_minus_e'] < 0 else '0' for f in fold_table],
            'per_fold_delta_signs_e_minus_a': [
                '+' if f['delta_e_minus_a'] > 0 else
                '-' if f['delta_e_minus_a'] < 0 else '0' for f in fold_table],
            'per_fold_delta_signs_e_minus_d': [
                '+' if f['delta_e_minus_d'] > 0 else
                '-' if f['delta_e_minus_d'] < 0 else '0' for f in fold_table],
            'fit_vocabulary_per_arm_per_fold': vocab,
            'fit_vocabulary_added_over_a': vocab_over_a,
        },
        'model': {'parameters': CW.CTX['MODEL'], 'penalty': 'L2 (default)',
                  'threads': 1, 'decision': 'positive iff logit > 0',
                  'per_arm_per_fold': {name: fit_info[name]
                                       for name in ('b0',) + ARMS}},
        'decision': {
            'verdict': verdict,
            'verdict_domain': 'closed set {CONTENT_SPECIFIC, PRESENCE_ONLY, '
                              'PARTIAL, NEITHER, NOT_RUNNABLE}',
            'coverage': coverage,
            'closed_set_uncovered_case': uncovered,
            'precedence': 'PARTIAL > CONTENT_SPECIFIC > PRESENCE_ONLY > NEITHER, '
                          'fixed in the docstring before the first fit',
            'primary_content_b_minus_e': {
                **content, 'comparison': 'b - e',
                'b_ahead_in_folds': b_ahead_folds,
                'meaning': 'real crossing lexeme vs a POS-matched donor lexeme '
                           'from the same document'},
            'secondary_presence_e_minus_a': {
                **presence, 'comparison': 'e - a',
                'meaning': 'POS-matched but wrong lexeme vs the neutral <P> anchor'},
            'descriptive_e_minus_d': {
                'interval': boot_cluster['delta']['e-d'],
                'pooled_delta': verdicts['e-d']['pooled_delta'],
                'status': 'descriptive only; does POS matching move F1 at all?'},
            'descriptive_b_minus_d_reproduced': {
                'interval': boot_cluster['delta']['b-d'],
                'pooled_delta': verdicts['b-d']['pooled_delta'],
                'published_point_estimate': EXPECTED_BD_POINT,
                'status': 'descriptive only; t_f32e5f04 reproduced'},
            'descriptive_d_minus_a_reproduced': {
                'interval': boot_cluster['delta']['d-a'],
                'pooled_delta': verdicts['d-a']['pooled_delta'],
                'published_point_estimate': EXPECTED_DA_POINT,
                'status': 'descriptive only; t_f32e5f04 reproduced'},
            'descriptive_b_minus_a': {
                'interval': boot_cluster['delta']['b-a'],
                'pooled_delta': verdicts['b-a']['pooled_delta'],
                'status': 'descriptive only; the published lexeme term, reproduced'},
            'rule': DECISION_RULE,
        },
        'selection_discipline': {
            'holdout_used_for_selection': False,
            'parameter_tuned_on_out_of_fold_predictions': False,
            'arms_chosen_before_scoring': list(ARMS),
            'pos_rule_fixed_before_first_e_fit': True,
            'fallback_rule_and_ceiling_fixed_before_first_e_fit': True,
            'donor_match_quality_tuned': False,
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
    try:
        main()
    except ValueError as exc:
        print(json.dumps({
            'dataset': 'VUA All POS official train targets only',
            'decision': {'verdict': 'NOT_RUNNABLE',
                         'verdict_domain': 'closed set {CONTENT_SPECIFIC, '
                                           'PRESENCE_ONLY, PARTIAL, NEITHER, '
                                           'NOT_RUNNABLE}',
                         'failure': str(exc)},
        }, indent=2))
        raise SystemExit(1)