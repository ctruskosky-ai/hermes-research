#!/usr/bin/env python3
"""Matched neighbor-window logistic models on the VUA document holdout (t_a29ab31d).

Follow-up to vua-all-pos-context.py (t_ce13d6b7): four logistic models that
differ ONLY in feature window/content, on byte-identical rows, split, and
hyperparameters:

    center    target token alone          {'C:w'}
    window1   target + immediate words    {'C:','L:','R:'}  (must reproduce
              the 2026-11-23 adjacent_logistic confusion counts exactly)
    window2   target + words within +-2   {'C:','L1:','L2:','R1:','R2:'}
    poslemma  target + center CLAWS tag + center lemma
              {'C:','P:','LM:'}, no neighbor words

Dataset/protocol frozen before scoring: official VUA All POS training targets
only (no official test gold, no tuning on the holdout); hold out a canonical
BNC document iff the big-endian first four SHA-256 bytes of its uppercase ASCII
code < 0x33333333; position-specific binary unigrams over casefolded
marker-stripped ETS tokens with BOS/EOS sentinels; DictVectorizer(sort=True);
LogisticRegression C=1 lbfgs single thread, ConvergenceWarning treated as
error; default decision positive iff logit > 0. Lemma/POS come from the <w>
type/lemma attributes of the pinned VUAMC.xml; per-token attribute provenance
is reproduced through the pinned ETS parser's own extract_xml_tag_text output
with is_metaphor disabled, and every sentence's surface token sequence is
asserted identical to the neutral marker-stripped map used by the 2026-11-23
run. Empty/missing attributes map to '<NA>'.

Confidence: document-cluster bootstrap (11 holdout documents, 2000 draws,
numpy default_rng seed 20261129, percentile 2.5/97.5) over frozen per-target
predictions; an iid per-target bootstrap is reported as secondary only.
Stdout is aggregate JSON; no corpus excerpts, token IDs or per-row data.

Usage: python vua-neighbor-window.py INPUT_DIR BABY_ZIP
INPUT_DIR holds current.xml, starter.zip, train.zip; BABY_ZIP is Oxford
2553.zip. Same pinned digests as vua-all-pos-context.py. Python 3.14.9,
lxml 6.0.2, scikit-learn 1.8.0, NumPy 2.5.5, SciPy 1.18.1, threadpoolctl 3.8.0.
"""

import argparse
from collections import Counter
import configparser
import json
from pathlib import Path
import runpy
import warnings

CTX = runpy.run_path(str(Path(__file__).with_name('vua-all-pos-context.py')))
PREV = CTX['PREVIOUS']
require = PREV['require']
PINS = CTX['PINS']
TEI = CTX['TEI']
XMLNS = '{http://www.w3.org/XML/1998/namespace}'
KINDS = ('center', 'window1', 'window2', 'poslemma')
BOOT_SEED = 20261129
BOOT_DRAWS = 2000
# Frozen from vua-all-pos-context-results.json (2026-11-23 run).
EXPECTED_FIT = {'documents': 57, 'fragments': 75, 'targets': 58702, 'positives': 8697}
EXPECTED_VALIDATION = {'documents': 11, 'fragments': 15, 'targets': 13909, 'positives': 2347}
EXPECTED_WINDOW1 = {'tp': 509, 'fp': 179, 'tn': 11383, 'fn': 1838}


def annotated_sentences(parser, xml, cfg):
    """(fragment, sentence) -> ((surface, pos, lemma), ...), neutral pass.

    Mirrors process_sentence/extract_xml traversal exactly but keeps the <w>
    element (or <hi>/<seg> subtoken element) that produced each token so
    type/lemma attributes align with the neutral surface sequences. A
    multi-word returned string contributes its element's attributes to every
    subtoken it splits into (documented approximation; count reported).
    """
    functions, types, subtypes, override = cfg
    tree = parser.ET.parse(str(xml))
    root = tree.getroot()
    out = {}
    multiword = 0
    for txt in root.findall('./' + TEI + 'text/' + TEI + 'group/' + TEI + 'text'):
        txt_id = txt.attrib[XMLNS + 'id']
        if txt_id not in parser.TRAINING_PARTION:
            continue
        for sentence in txt.findall('.//' + TEI + 's'):
            sentence_id = sentence.get('n')
            tokens = []
            for node in sentence.findall('*'):
                if node.tag == TEI + 'hi':
                    elements = node.findall('*')
                else:
                    elements = [node]
                for element in elements:
                    text = parser.extract_xml_tag_text(
                        txt_id, sentence_id, TEI, element,
                        functions, types, subtypes, override)
                    if text is None or text == '':
                        continue
                    pieces = text.replace('M_', '').split()
                    if len(pieces) > 1:
                        multiword += 1
                    for piece in pieces:
                        tokens.append((piece, element.get('type'), element.get('lemma')))
            key = (txt_id, sentence_id)
            require(key not in out, 'duplicate sentence ID in annotated pass')
            out[key] = tuple(tokens)
    return out, multiword


def features_from(tokens, offset, kind):
    """tokens: ((surface, pos, lemma), ...); offset: 1-based target position.

    All surface keys are casefolded, matching CTX features() exactly.
    """
    surface = tokens[offset - 1][0].casefold()
    if kind == 'center':
        return {'C:' + surface: 1}
    if kind == 'poslemma':
        _, pos, lemma = tokens[offset - 1]
        return {'C:' + surface: 1,
                'P:' + (pos or '<NA>'): 1,
                'LM:' + ((lemma or '').casefold() or '<NA>'): 1}
    width = {'window1': 1, 'window2': 2}[kind]
    features = {'C:' + surface: 1}
    for delta in range(-width, width + 1):
        if delta == 0:
            continue
        name = 'L' if delta < 0 else 'R'
        if width == 2:
            name += str(abs(delta))
        else:
            require(width == 1, 'unexpected width')
        index = offset - 1 + delta
        if 0 <= index < len(tokens):
            features[name + ':' + tokens[index][0].casefold()] = 1
        else:
            features[name + (':<BOS>' if delta < 0 else ':<EOS>')] = 1
    return features


def build(root, baby):
    for name, expected in PINS.items():
        require(PREV['digest'](baby if name == 'baby.zip' else root / name) == expected,
                f'unrecognized input: {name}')
    xml = root / 'current.xml'
    targets = PREV['read_targets'](root / 'train.zip', 'all_pos_tokens.csv', True, 72611)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=SyntaxWarning, message='.*invalid escape sequence.*')
        parser = PREV['load_parser'](root / 'starter.zip', 'vua_xml_parser.py')
    config = configparser.ConfigParser()
    config.read_string(PREV['member'](root / 'starter.zip', 'setup.cfg').decode('ascii'))
    params = config['params']
    cfg = tuple(set(params[k].split(',')) for k in ('functions', 'types', 'subtypes'))
    cfg += (params.getboolean('function_override'),)
    neutral = PREV['sentence_map'](parser, xml, cfg, True)
    PREV['align'](targets, neutral, parser.TRAINING_PARTION, 90)
    require(len(neutral) == 12122, 'unexpected ETS training sentence row count')
    mapping, audit = CTX['map_sources'](xml, baby, set(parser.TRAINING_PARTION))
    original = parser.is_metaphor
    parser.is_metaphor = lambda *_: 0
    try:
        annotated, multiword = annotated_sentences(parser, xml, cfg)
    finally:
        parser.is_metaphor = original
    require(set(annotated) == set(neutral), 'annotated pass sentence keys disagree')
    for key, tokens in neutral.items():
        require(tuple(t[0] for t in annotated[key]) == tokens,
                f'annotated surface mismatch at {key[0]} {key[1]}')
    missing = Counter()
    for tokens in annotated.values():
        for _, pos, lemma in tokens:
            missing['missing_pos'] += not pos
            missing['missing_lemma'] += not lemma
            missing['tokens'] += 1
    fit, validation = [], []
    for key, label in sorted(targets.items()):
        frag, sent, offset = key
        code = mapping[frag]
        tokens = annotated[(frag, sent)]
        features = {kind: features_from(tokens, offset, kind) for kind in KINDS}
        require(features['window1'] == CTX['features'](neutral[(frag, sent)], offset),
                'window1 features differ from 2026-11-23 runner')
        (validation if CTX['holdout'](code) else fit).append((code, frag, sent, offset, label, features))
    require(fit and validation and {r[0] for r in fit}.isdisjoint(r[0] for r in validation)
            and {r[1] for r in fit}.isdisjoint(r[1] for r in validation), 'partition leakage or empty split')
    require(split_summary(fit) == EXPECTED_FIT
            and split_summary(validation) == EXPECTED_VALIDATION,
            'rows/split differ from 2026-11-23 run')
    return fit, validation, audit, missing, multiword, (xml, cfg, [(parser, neutral)])


def split_summary(rows):
    return {'documents': len({r[0] for r in rows}), 'fragments': len({r[1] for r in rows}),
            'targets': len(rows), 'positives': sum(r[4] for r in rows)}


def f1_positive(gold, pred):
    tp = int(((gold == 1) & (pred == 1)).sum())
    fp = int(((gold == 0) & (pred == 1)).sum())
    fn = int(((gold == 1) & (pred == 0)).sum())
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def bootstrap(series, groups, clusters, draws):
    """Percentile CIs per column and per delta over cluster-resampled rows.

    groups[name] = (gold_array, boolean_mask_array)
    """
    import numpy as np

    keys = list(series)
    names = list(groups)
    table = np.empty((draws, len(names) * len(keys)))
    unique = sorted(set(clusters))
    per_cluster = [np.flatnonzero(np.asarray(clusters) == code) for code in unique]
    rng = np.random.default_rng(BOOT_SEED)
    for draw in range(draws):
        picked = rng.integers(len(unique), size=len(unique))
        rows = np.concatenate([per_cluster[i] for i in picked])
        for gi, name in enumerate(names):
            group_gold, mask = groups[name]
            grow = rows[mask[rows]]
            group_gold_arr = group_gold[grow]
            for ki, key in enumerate(keys):
                table[draw, gi * len(keys) + ki] = f1_positive(group_gold_arr, series[key][grow])
    columns = {f'{name}|{key}': np.percentile(table[:, gi * len(keys) + ki], [2.5, 97.5])
               for gi, name in enumerate(names) for ki, key in enumerate(keys)}
    deltas = {}
    for name in names:
        offset = names.index(name) * len(keys)
        bases = {'center': keys.index('center'), 'window1': keys.index('window1'),
                 'lexical_lookup': keys.index('lexical_lookup')}
        for key in keys:
            col = table[:, offset + keys.index(key)]
            for base_name, base_index in bases.items():
                if key == base_name:
                    continue
                deltas[f'{name}|{key}-{base_name}'] = np.percentile(
                    col - table[:, offset + base_index], [2.5, 97.5])
    return {'per_series_cluster_bootstrap': {k: [round(v, 6) for v in x] for k, x in columns.items()},
            'delta_cluster_bootstrap': {k: [round(v, 6) for v in x] for k, x in deltas.items()}}


def main():
    from importlib.metadata import version

    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('baby_zip', type=Path)
    args = cli.parse_args()

    fit, validation, audit, missing, multiword, checks = build(args.inputs, args.baby_zip)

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
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        for kind in KINDS:
            vector = DictVectorizer(sparse=True, sort=True)
            train_x = vector.fit_transform([r[5][kind] for r in fit])
            model = LogisticRegression(**CTX['MODEL']).fit(train_x, [r[4] for r in fit])
            predictions[kind] = tuple(map(int, model.predict(vector.transform([r[5][kind] for r in validation]))))
            model_info[kind] = {'fit_features': int(train_x.shape[1]), 'iterations': int(model.n_iter_[0])}

    # Regression gate against the 2026-11-23 stored run before anything else.
    w1 = PREV['metrics']((validation[i][4], predictions['window1'][i]) for i in range(len(validation)))
    require({k: w1[k] for k in ('tp', 'fp', 'tn', 'fn')} == EXPECTED_WINDOW1,
            'window1 does not reproduce the 2026-11-23 adjacent_logistic counts')
    lookup = PREV['metrics']((validation[i][4], predictions['lexical_lookup'][i]) for i in range(len(validation)))
    require(abs(lookup['positive_f1'] - 0.453125) < 1e-12, 'lexical comparator drifted')

    # Only after predictions are frozen: the 2026-11-23 alignment verification.
    sentence_count, target_sentence_count, aligned_count = CTX['verify_alignment'](
        checks, args.inputs / 'train.zip')

    scores = {}
    gold = np.asarray([r[4] for r in validation])
    groups = {}
    for group, select in [('overall', None), ('seen_center', True), ('unseen_center', False)]:
        mask = np.array([select is None or value == select for value in seen])
        indices = np.flatnonzero(mask)
        groups[group] = (gold, mask)
        scores[group] = {'targets': int(len(indices)), 'positives': int(gold[indices].sum())}
        for name, preds in predictions.items():
            scores[group][name] = PREV['metrics']((validation[i][4], preds[i]) for i in indices)

    series = {name: np.asarray(preds) for name, preds in predictions.items()}
    cluster_ids = [r[0] for r in validation]
    boot_cluster = bootstrap(series, groups, cluster_ids, BOOT_DRAWS)
    boot_iid_draws = 1000
    rng = np.random.default_rng(BOOT_SEED + 1)
    names = list(series)
    table = np.empty((boot_iid_draws, len(names)))
    for draw in range(boot_iid_draws):
        rows = rng.integers(len(gold), size=len(gold))
        for ni, name in enumerate(names):
            table[draw, ni] = f1_positive(gold[rows], series[name][rows])
    boot_iid = {name: [round(v, 6) for v in np.percentile(table[:, ni], [2.5, 97.5])]
                for ni, name in enumerate(names)}

    print(json.dumps({
        'dataset': 'VUA All POS official train targets only; not official test or DeepMet',
        'split': 'Hold out if big-endian first four SHA-256 bytes of exact uppercase ASCII BNC code < 0x33333333.',
        'fit': split_summary(fit), 'validation': split_summary(validation),
        'overlap': {'documents': 0, 'fragments': 0, 'target_ids': 0},
        'alignment': {**audit, 'ets_training_sentence_rows': sentence_count,
                      'target_bearing_sentences': target_sentence_count, 'aligned_targets': aligned_count,
                      'marker_stripped_reference_parity': True, 'training_marker_gold_disagreements': 0,
                      'annotated_pass': {'multiword_token_elements': multiword,
                                         'attribute_counts_over_all_training_tokens': dict(missing),
                                         'surface_parity_with_neutral_map': True}},
        'configurations': {
            'center': 'Casefolded center token only.',
            'window1': 'Identical to the 2026-11-23 adjacent runner: center + immediate left/right '
                       'casefolded tokens, BOS/EOS sentinels.',
            'window2': 'Center + position-specific tokens within +-2, BOS/EOS sentinels.',
            'poslemma': 'Center token + center CLAWS type + center lemma (casefolded), no neighbor words; '
                        'missing attributes as <NA>.',
        },
        'common_protocol': 'Identical rows, SHA-256 document split, casefolded surface tokens, '
                           'DictVectorizer(sort=True) train-only vocabulary, LogisticRegression '
                           '(lbfgs, C=1, max_iter=1000, tol=1e-6, random_state=0), single thread, '
                           'ConvergenceWarning as error, positive iff logit > 0; configurations '
                           'differ only in the feature dict.',
        'model': {'parameters': CTX['MODEL'], 'penalty': 'L2 (default)', 'threads': 1,
                  'decision': 'positive iff logit > 0', 'per_configuration': model_info},
        'bootstrap': {'seed': BOOT_SEED, 'draws': BOOT_DRAWS,
                      'unit': 'holdout document (11 clusters), percentile 2.5/97.5',
                      'note': 'Predictions frozen before bootstrapping; deltas vs center and window1.',
                      'iid_per_target_secondary_draws': boot_iid_draws,
                      'cluster': boot_cluster, 'iid': boot_iid},
        'regression': {'window1_confusion_matches_2026_11_23': True,
                       'lexical_f1_matches_2026_11_23': True,
                       'split_sizes_match_2026_11_23': True},
        'versions': {p: version(p) for p in ('lxml', 'scikit-learn', 'numpy', 'scipy', 'threadpoolctl')},
        'scores': scores,
        'f1_difference_window1_minus_lookup': {
            k: scores[k]['window1']['positive_f1'] - scores[k]['lexical_lookup']['positive_f1']
            for k in scores},
        'input_sha256': PINS,
    }, indent=2))


if __name__ == '__main__':
    main()
