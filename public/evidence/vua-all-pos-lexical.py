#!/usr/bin/env python3
"""Non-commercial VUA All POS check; prints only aggregate JSON on success.

Requires Python 3 and lxml==6.0.2. From the ETS v1.0 release below obtain
these files under the indicated names in a private local INPUTS directory:
    naacl_flp_starter_kit.zip -> starter.zip
    naacl_flp_testing_kit.zip -> kit.zip
    naacl_flp_train_gold_labels.zip -> train.zip
    naacl_flp_test_tokens.zip -> test.zip
    naacl_flp_test_gold_labels.zip -> gold.zip (scoring only)
https://github.com/EducationalTestingService/metaphor/releases/tag/v1.0
Obtain VUAMC.xml as current.xml from Oxford Text Archive item 2541 (or
extract the identical 2541/VUAMC.xml from the archive linked by ETS):
https://llds.ling-phil.ox.ac.uk/llds/xmlui/handle/20.500.14106/2541
Review the corpus conditions and BNC User Licence before use:
https://llds.ling-phil.ox.ac.uk/llds/xmlui/page/licence-bnc

Run: python vua-all-pos-lexical.py INPUTS > vua-all-pos-lexical-results.json
No network calls, corpus excerpts, target IDs, or individual outputs.
"""

import argparse
from collections import Counter
import configparser
from hashlib import sha256
import json
from pathlib import Path
import re
from types import ModuleType
from zipfile import ZipFile

PINNED = {
    'current.xml': '0ac1a77cc1879aa0c87e2879481d0e1e3f28e36b1701893c096a33ff11aa6e0d',
    'starter.zip': '913317898df5f62d0ebd5b7f98bc215e2a120ee8266ec7736cc2de3af98732b1',
    'kit.zip': '5819bbaa4c30012e1e53db0557ca30201732bc85f21d3ff3b0a124ad8c4b9bd9',
    'train.zip': 'af1bafe12e4ae24d7b1dc807f06c1568034547b166d26927b9d23640be50fd45',
    'test.zip': '1bc04e846b2058d6c0819d6526a6710306b2aa95f7f2141e7d14c49b7860a13d',
}
ID = re.compile(r'([a-z0-9]+-fragment[0-9]+)_([0-9]+[a-z]?)_([1-9][0-9]*)')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        from hashlib import file_digest
        return file_digest(stream, sha256).hexdigest()


def member(path, name):
    with ZipFile(path) as archive:
        require(archive.namelist().count(name) == 1, 'missing/duplicate ZIP member')
        return archive.read(name)


def read_targets(path, name, labeled, count):
    rows = {}
    for line in member(path, name).decode('ascii').splitlines():
        fields = line.split(',')
        match = ID.fullmatch(fields[0])
        if match is None or len(fields) != (2 if labeled else 1):
            raise ValueError('malformed target row')
        require(not labeled or fields[1] in ('0', '1'), 'non-binary label')
        frag, sent, offset = match.groups()
        key = (frag, sent, int(offset))
        require(key not in rows, 'duplicate target ID')
        rows[key] = int(fields[1]) if labeled else None
    require(len(rows) == count, 'unexpected target denominator')
    return rows


def load_parser(path, name):
    # Execute only the hash-pinned, directly inspected ETS kit member.
    module = ModuleType(name)
    exec(compile(member(path, name), name, 'exec'), module.__dict__)
    return module


def sentence_map(parser, xml, cfg, neutral):
    original = parser.is_metaphor
    if neutral:
        parser.is_metaphor = lambda *_: 0
    try:
        rows = parser.extract_xml(str(xml), *cfg)
    finally:
        if neutral:
            parser.is_metaphor = original
    sentences = {}
    for row in rows:
        key = row['txt_id'], row['sentence_id']
        require(key not in sentences, 'duplicate sentence ID in parser output')
        sentences[key] = tuple(row['sentence_txt'].replace('M_', '').split())
    return sentences


def align(targets, sentences, expected_parts, count):
    require(len(expected_parts) == count and len(set(expected_parts)) == count,
            'wrong or duplicate official fragments')
    require({f for f, _, _ in targets} == {f for f, _ in sentences} == set(expected_parts),
            'target, parser, and official fragment sets disagree')
    result = {}
    for key in targets:
        frag, sent, offset = key
        tokens = sentences.get((frag, sent))
        if tokens is None or not 1 <= offset <= len(tokens):
            raise ValueError('unresolved sentence/offset')
        result[key] = tokens[offset - 1].casefold()
    return result


def fit_and_predict(root):
    for name, expected in PINNED.items():
        require(digest(root / name) == expected, f'unrecognized input: {name}')
    train = read_targets(root / 'train.zip', 'all_pos_tokens.csv', True, 72611)
    test = read_targets(root / 'test.zip', 'all_pos_tokens_test.csv', False, 22196)
    require({f for f, _, _ in train}.isdisjoint(f for f, _, _ in test), 'split fragment overlap')
    starter = load_parser(root / 'starter.zip', 'vua_xml_parser.py')
    testing = load_parser(root / 'kit.zip', 'vua_xml_parser_test.py')
    config = configparser.ConfigParser()
    config.read_string(member(root / 'starter.zip', 'setup.cfg').decode('ascii'))
    params = config['params']
    cfg = tuple(set(params[k].split(',')) for k in ('functions', 'types', 'subtypes'))
    cfg += (params.getboolean('function_override'),)
    xml = root / 'current.xml'
    aligned = []
    alignment_checks = []
    for targets, parser, partition, count in (
        (train, starter, starter.TRAINING_PARTION, 90),
        (test, testing, testing.TESTING_PARTION, 27),
    ):
        # The pinned kits consult XML metaphor annotations only via this
        # neutralized classifier. The reference alignment audit runs later.
        neutral = sentence_map(parser, xml, cfg, True)
        aligned.append(align(targets, neutral, partition, count))
        alignment_checks.append((parser, neutral))
    train_words, test_words = aligned
    counts = (Counter(), Counter())
    for key, label in train.items():
        counts[label][train_words[key]] += 1
    # Freeze predictions as immutable tuples before the scoring phase opens gold.
    predictions = tuple((key, int(counts[1][word] > counts[0][word]))
                        for key, word in test_words.items())
    unseen = sum(word not in counts[0] and word not in counts[1] for word in test_words.values())
    return predictions, unseen, (xml, cfg, alignment_checks)


def verify_reference_alignment(xml, cfg, checks):
    # Scoring-stage gate only: never use the unmodified ETS parser to revise
    # features or predictions. It can consult the XML annotations internally.
    for parser, neutral in checks:
        official = sentence_map(parser, xml, cfg, False)
        require(neutral == official, 'neutralized and official parser tokenization disagree')


def metrics(pairs):
    cells = Counter(pairs)  # (gold, prediction)
    tp, fp, tn, fn = (cells[1, 1], cells[0, 1], cells[0, 0], cells[1, 0])
    return {'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            'positive_precision': tp / (tp + fp) if tp + fp else 0.0,
            'positive_recall': tp / (tp + fn) if tp + fn else 0.0,
            'positive_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def score(gold_path, predictions, unseen):
    gold_digest = digest(gold_path)
    require(gold_digest == 'dabe7386ba29f222a0be299002b1b0f2954c99099518f7b23543c47e6641cb27',
            'unrecognized input: gold.zip')
    gold = read_targets(gold_path, 'all_pos_tokens.csv', True, len(predictions))
    require(gold.keys() == {key for key, _ in predictions}, 'gold/test ID mismatch')
    return {
        'benchmark': '2020 VUA All POS',
        'rule': 'Casefold ETS token; predict positive iff train positives > train negatives.',
        'train_targets': 72611, 'test_targets': len(predictions),
        'train_fragments': 90, 'test_fragments': 27,
        'unseen_test_targets': unseen,
        'lexical_lookup': metrics((gold[key], prediction) for key, prediction in predictions),
        'always_metaphor': metrics((gold[key], 1) for key, _ in predictions),
        'input_sha256': {**PINNED, 'gold.zip': gold_digest},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('inputs', type=Path)
    args = cli.parse_args()
    predictions, unseen, checks = fit_and_predict(args.inputs)
    verify_reference_alignment(*checks)
    print(json.dumps(score(args.inputs / 'gold.zip', predictions, unseen), indent=2))


if __name__ == '__main__':
    main()
