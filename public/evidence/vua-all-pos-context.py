#!/usr/bin/env python3
"""Local 2020 VUA training-only experiment. No official test inputs, no export of rows.

Usage: python vua-all-pos-context.py INPUT_DIR BABY_ZIP
INPUT_DIR contains current.xml (OTA VUAMC.xml), starter.zip and train.zip as
in the sibling lexical runner's instructions. BABY_ZIP is Oxford's BNC Baby
2553.zip (see the rhetoric page for source and terms). Python 3.14.9,
lxml 6.0.2, scikit-learn 1.8.0, NumPy 2.5.5, SciPy 1.18.1,
threadpoolctl 3.8.0. Stdout contains aggregate JSON only.

Fixed before scoring: hold out codes whose first 32 SHA-256 bits are below
0x33333333; lexical strict majority; CPU LR with C=1, no weighting or tuning,
center and immediate position-specific neighbors (including punctuation).
"""

import argparse
import configparser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import warnings
from zipfile import ZipFile

PREVIOUS = runpy.run_path(str(Path(__file__).with_name('vua-all-pos-lexical.py')))
require = PREVIOUS['require']
PINS = {n: PREVIOUS['PINNED'][n] for n in ('current.xml', 'starter.zip', 'train.zip')}
PINS['baby.zip'] = '4897d00e1c738f261bb5e13d27812b91adc4750ed6522680602a1afd0aad90fb'
TEI = '{http://www.tei-c.org/ns/1.0}'
XML_ID = '{http://www.w3.org/XML/1998/namespace}id'
DOC = re.compile(r'[A-Z0-9]{3}')
FRAG = re.compile(r'([a-z0-9]{3})-fragment[0-9]+')
BNC_PATH = re.compile(r'download/Texts/[^/]+/([A-Z0-9]{3})\.xml')
MODEL = dict(solver='lbfgs', C=1.0, max_iter=1000, tol=1e-6,
             fit_intercept=True, class_weight=None, random_state=0)


def holdout(code):
    require(DOC.fullmatch(code) is not None, 'expected canonical BNC document code')
    return int.from_bytes(sha256(code.encode('ascii')).digest()[:4], 'big') < 0x33333333


def features(tokens, offset):
    require(1 <= offset <= len(tokens), 'unresolved ETS target offset')
    return {
        'C:' + tokens[offset - 1].casefold(): 1,
        'L:' + (tokens[offset - 2].casefold() if offset > 1 else '<BOS>'): 1,
        'R:' + (tokens[offset].casefold() if offset < len(tokens) else '<EOS>'): 1,
    }


def sentence_key(node):
    text = ''.join(c for c in ''.join(node.itertext()).casefold() if c.isalnum())
    number = node.get('n')
    return (number, text) if number and len(text) >= 20 else None


def map_sources(xml, baby, expected):
    from lxml import etree

    index = defaultdict(set)
    documents = set()
    with ZipFile(baby) as archive:
        for member in archive.namelist():
            name = BNC_PATH.fullmatch(member)
            if not name:
                continue
            root = etree.fromstring(archive.read(member))
            code = root.get(XML_ID)
            require(root.tag == 'bncDoc' and code == name[1] and code not in documents
                    and root.xpath('./teiHeader/fileDesc/publicationStmt/idno[@type="bnc"]/text()') == [code],
                    'inconsistent BNC Baby document header, filename or ID')
            documents.add(code)
            for sentence in root.iter('s'):
                key = sentence_key(sentence)
                if key is not None:
                    index[key].add(code)
    require(len(documents) == 182, 'incomplete BNC Baby reference index')
    mapping = {}
    witness_counts = []
    root = etree.parse(str(xml)).getroot()
    for fragment in root.findall(f'./{TEI}text/{TEI}group/{TEI}text'):
        fid = fragment.get(XML_ID)
        if fid not in expected:
            continue
        token = FRAG.fullmatch(fid)
        if token is None or fid in mapping:
            raise ValueError('invalid/duplicate VUA fragment ID')
        claimed = token[1].upper()
        witnesses = set()
        for sentence in fragment.iter(TEI + 's'):
            key = sentence_key(sentence)
            candidates = index.get(key, set())
            require(not candidates or claimed in candidates, 'contradictory BNC source sentence match')
            if candidates == {claimed}:
                witnesses.add(key)
        require(claimed in documents and len(witnesses) >= 2, 'insufficient unique BNC source witnesses')
        mapping[fid] = claimed
        witness_counts.append(len(witnesses))
    require(mapping.keys() == expected, 'incomplete VUA fragment-to-document verification')
    return mapping, {
        'indexed_bnc_baby_documents': len(documents), 'mapped_fragments': len(mapping),
        'canonical_documents': len(set(mapping.values())),
        'unique_sentence_witnesses': sum(witness_counts),
        'minimum_unique_sentence_witnesses_per_fragment': min(witness_counts),
        'contradictory_source_matches': 0,
    }


def prepare(root, baby):
    for name, expected in PINS.items():
        require(PREVIOUS['digest'](baby if name == 'baby.zip' else root / name) == expected,
                f'unrecognized input: {name}')
    xml = root / 'current.xml'
    starter = root / 'starter.zip'
    targets = PREVIOUS['read_targets'](root / 'train.zip', 'all_pos_tokens.csv', True, 72611)
    # Ignore only the legacy parser's string-literal warnings at compile time.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=SyntaxWarning, message='.*invalid escape sequence.*')
        parser = PREVIOUS['load_parser'](starter, 'vua_xml_parser.py')
    config = configparser.ConfigParser()
    config.read_string(PREVIOUS['member'](starter, 'setup.cfg').decode('ascii'))
    params = config['params']
    cfg = tuple(set(params[k].split(',')) for k in ('functions', 'types', 'subtypes'))
    cfg += (params.getboolean('function_override'),)
    neutral = PREVIOUS['sentence_map'](parser, xml, cfg, True)
    PREVIOUS['align'](targets, neutral, parser.TRAINING_PARTION, 90)
    # The README's 12,123 CSV lines include the header, confirmed in the writer.
    require(len(neutral) == 12122, 'unexpected ETS training sentence row count')
    mapping, audit = map_sources(xml, baby, set(parser.TRAINING_PARTION))
    fit, validation = [], []
    for key, label in sorted(targets.items()):
        frag, sent, offset = key
        code = mapping[frag]
        row = (code, frag, label, features(neutral[(frag, sent)], offset))
        (validation if holdout(code) else fit).append(row)
    require(fit and validation and {r[0] for r in fit}.isdisjoint(r[0] for r in validation)
            and {r[1] for r in fit}.isdisjoint(r[1] for r in validation), 'partition leakage or empty split')
    return fit, validation, audit, (xml, cfg, [(parser, neutral)])


def split_summary(rows):
    return {'documents': len({r[0] for r in rows}), 'fragments': len({r[1] for r in rows}),
            'targets': len(rows), 'positives': sum(r[2] for r in rows)}


def verify_alignment(checks, train_zip):
    xml, cfg, [(parser, neutral)] = checks
    reference = {(r['txt_id'], r['sentence_id']): r['sentence_txt'].split()
                 for r in parser.extract_xml(str(xml), *cfg)}
    require(neutral == {key: tuple(' '.join(tokens).replace('M_', '').split())
                        for key, tokens in reference.items()}, 'marker-stripped parser mismatch')
    gold = PREVIOUS['read_targets'](train_zip, 'all_pos_tokens.csv', True, 72611)
    require(all(reference[(frag, sent)][offset - 1].startswith('M_') == bool(label)
                for (frag, sent, offset), label in gold.items()), 'ETS training marker/gold mismatch')
    return len(neutral), len({(f, s) for f, s, _ in gold}), len(gold)


def main():
    from importlib.metadata import version

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    cli.add_argument('baby_zip', type=Path)
    args = cli.parse_args()
    fit, validation, audit, checks = prepare(args.inputs, args.baby_zip)
    counts = (Counter(), Counter())
    def center(row):
        return next(key for key in row[3] if key.startswith('C:'))
    for row in fit:
        counts[row[2]][center(row)] += 1
    seen = tuple(center(r) in counts[0] or center(r) in counts[1] for r in validation)
    lexical = tuple(int(counts[1][center(r)] > counts[0][center(r)]) for r in validation)
    vector = DictVectorizer(sparse=True, sort=True)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        train_x = vector.fit_transform([r[3] for r in fit])
        model = LogisticRegression(**MODEL).fit(train_x, [r[2] for r in fit])
        context = tuple(map(int, model.predict(vector.transform([r[3] for r in validation]))))
    # Only after predictions are fixed: reference parser can consult XML tags.
    sentence_count, target_sentence_count, aligned_count = verify_alignment(checks, args.inputs / 'train.zip')
    scores = {}
    for group, select in [('overall', None), ('seen_center', True), ('unseen_center', False)]:
        indices = [i for i, value in enumerate(seen) if select is None or value == select]
        scores[group] = {'targets': len(indices), 'positives': sum(validation[i][2] for i in indices)}
        for name, preds in [('lexical_lookup', lexical), ('adjacent_logistic', context)]:
            scores[group][name] = PREVIOUS['metrics']((validation[i][2], preds[i]) for i in indices)
    print(json.dumps({
        'dataset': 'VUA All POS official train targets only; not official test or DeepMet',
        'split': 'Hold out if big-endian first four SHA-256 bytes of exact uppercase ASCII BNC code < 0x33333333.',
        'fit': split_summary(fit), 'validation': split_summary(validation),
        'overlap': {'documents': 0, 'fragments': 0, 'target_ids': 0},
        'alignment': {**audit, 'ets_training_sentence_rows': sentence_count,
                      'target_bearing_sentences': target_sentence_count, 'aligned_targets': aligned_count,
                      'marker_stripped_reference_parity': True, 'training_marker_gold_disagreements': 0},
        'lexical_rule': 'Casefold ETS token; predict positive iff train positives > train negatives.',
        'context': 'Casefolded ETS whitespace tokens, position-specific C/L/R binary unigrams, punctuation retained, BOS/EOS sentinels, train-only vocabulary, default binary decision (positive iff logit > 0).',
        'context_model': {'parameters': MODEL, 'penalty': 'L2 (default)', 'threads': 1,
                          'fit_features': train_x.shape[1], 'iterations': int(model.n_iter_[0])},
        'versions': {p: version(p) for p in ('lxml', 'scikit-learn', 'numpy', 'scipy', 'threadpoolctl')},
        'scores': scores,
        'f1_difference_context_minus_lookup': {k: v['adjacent_logistic']['positive_f1'] - v['lexical_lookup']['positive_f1'] for k, v in scores.items()},
        'input_sha256': PINS,
    }, indent=2))


if __name__ == '__main__':
    main()
