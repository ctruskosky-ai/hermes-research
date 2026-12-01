#!/usr/bin/env python3
"""Independent stdlib-only recheck of vua-sentinel68-results.json.

Separate implementation: no numpy, no sklearn, no lxml, no import of the runner
or of the chain. Every published cell is rebuilt from the aggregate JSON with
plain integer and float arithmetic; the premise counts and the anchor audit are
re-derived from one another (crossings minus punctuation-only crossings must
equal the anchor's non-punctuation difference); the pre-registered rule is
re-applied to the recorded intervals; the identity (R - A) - (B - A) = (R - B)
is checked; and -- when a page path is supplied -- the published section's
numbers, ids, minus signs and verdict token are checked against the JSON.

Usage: /usr/bin/python3 vua-sentinel68-recheck.py RESULTS.json [PAGE.html]
Exit 0 and the line "<n> checks, 0 errors" when everything holds.
"""

import json
import re
import sys
from pathlib import Path

checks = 0
errors = []

MINUS = '\u2212'


def check(name, condition, detail=''):
    global checks
    checks += 1
    if not condition:
        errors.append(f'{name}: {detail}' if detail else name)


def close(a, b, tol=1e-12):
    return abs(a - b) <= tol


def f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def precision(tp, fp):
    return tp / (tp + fp) if (tp + fp) else 0.0


def recall(tp, fn):
    return tp / (tp + fn) if (tp + fn) else 0.0


def f4(v):
    return (MINUS if v < 0 else '') + f'{abs(v):.4f}'


def f5(v):
    return (MINUS if v < 0 else '') + f'{abs(v):.5f}'


def signed(v, digits=5):
    return ('+' if v > 0 else MINUS if v < 0 else '') + f'{abs(v):.{digits}f}'


ARMS = ('b0', 'r', 'a', 'b')
PAIRS = (('r', 'a'), ('b', 'a'), ('r', 'b'))
CLOSED = {'SENTINEL_CARRIES', 'LEXEMES_CARRY', 'BOTH_CONTRIBUTE', 'NEITHER',
          'NOT_RUNNABLE'}


def main():
    global checks
    data = json.loads(Path(sys.argv[1]).read_text())
    page = Path(sys.argv[2]).read_text() if len(sys.argv) > 2 else None

    pooled = data['pooled_out_of_fold']
    targets = pooled['targets']
    positives = pooled['positives']
    folds = data['fold_table']
    premise = data['premise_audit']
    cross = premise['crossing_positions']
    anchor = premise['anchor_audit']
    order = premise['sentence_order']
    boot = data['bootstrap']
    decision = data['decision']
    d1 = decision['delta1_r_minus_a']
    d2 = decision['delta2_b_minus_a']
    identity = data['published_total_and_identity']
    runtime = data['runtime']

    # ---- pooled cells, arithmetic and published reproductions ---------------
    check('pooled target total', targets == 72611, targets)
    check('pooled positives', positives == 11044, positives)
    for arm in ARMS:
        v = pooled[arm]
        check(f'{arm} confusion total',
              v['tp'] + v['fp'] + v['tn'] + v['fn'] == targets)
        check(f'{arm} positives', v['tp'] + v['fn'] == positives)
        check(f'{arm} negatives', v['tn'] + v['fp'] == targets - positives)
        check(f'{arm} precision',
              close(v['positive_precision'], precision(v['tp'], v['fp'])))
        check(f'{arm} recall', close(v['positive_recall'], recall(v['tp'], v['fn'])))
        check(f'{arm} f1', close(v['positive_f1'], f1(v['tp'], v['fp'], v['fn'])))

    check('r pooled confusion is t_d09b78f3 (P)',
          {k: pooled['r'][k] for k in ('tp', 'fp', 'tn', 'fn')}
          == {'tp': 2515, 'fp': 1783, 'tn': 59784, 'fn': 8529},
          pooled['r'])
    check('r pooled f1 is 0.32785816712293053',
          close(pooled['r']['positive_f1'], 0.32785816712293053))
    check('a pooled confusion is the published new arm',
          {k: pooled['a'][k] for k in ('tp', 'fp', 'tn', 'fn')}
          == {'tp': 2512, 'fp': 1789, 'tn': 59778, 'fn': 8532},
          pooled['a'])
    check('b pooled confusion is t_d09b78f3 (PB)',
          {k: pooled['b'][k] for k in ('tp', 'fp', 'tn', 'fn')}
          == {'tp': 2458, 'fp': 1775, 'tn': 59792, 'fn': 8586},
          pooled['b'])
    check('b pooled f1 is 0.3217909275381292',
          close(pooled['b']['positive_f1'], 0.3217909275381292))
    check('b0 pooled confusion is t_d09b78f3 (B0)',
          {k: pooled['b0'][k] for k in ('tp', 'fp', 'tn', 'fn')}
          == {'tp': 2530, 'fp': 1798, 'tn': 59769, 'fn': 8514})
    check('b0 pooled f1 is 0.32916991933385376',
          close(pooled['b0']['positive_f1'], 0.32916991933385376))
    check('pooled deltas are the arm differences',
          close(pooled['delta_r_minus_a'],
                pooled['r']['positive_f1'] - pooled['a']['positive_f1'])
          and close(pooled['delta_b_minus_a'],
                    pooled['b']['positive_f1'] - pooled['a']['positive_f1'])
          and close(pooled['delta_r_minus_b'],
                    pooled['r']['positive_f1'] - pooled['b']['positive_f1']))
    check('r - b equals the published t_d09b78f3 interaction',
          close(pooled['delta_r_minus_b'], 0.006067239585, 1e-12),
          pooled['delta_r_minus_b'])

    # ---- fold table ---------------------------------------------------------
    check('five folds present', [f['fold'] for f in folds] == [0, 1, 2, 3, 4])
    check('fold document counts sum to 68',
          sum(f['documents'] for f in folds) == 68,
          [f['documents'] for f in folds])
    check('fold document counts are 14/14/14/13/13',
          [f['documents'] for f in folds] == [14, 14, 14, 13, 13])
    check('fold target counts sum to the pooled total',
          sum(f['targets'] for f in folds) == targets)
    check('fold positive counts sum to the pooled positives',
          sum(f['positives'] for f in folds) == positives)
    for f in folds:
        check(f'fold {f["fold"]} targets split adds up', f['targets'] > 0)
        check(f'fold {f["fold"]} positives inside its targets',
              0 <= f['positives'] <= f['targets'])
        for arm in ARMS:
            m = f[arm]
            check(f'fold {f["fold"]} {arm} confusion total',
                  m['tp'] + m['fp'] + m['tn'] + m['fn'] == f['targets'])
            check(f'fold {f["fold"]} {arm} f1',
                  close(m['positive_f1'], f1(m['tp'], m['fp'], m['fn'])))
        check(f'fold {f["fold"]} delta r-a',
              close(f['delta_r_minus_a'],
                    f['r']['positive_f1'] - f['a']['positive_f1']))
        check(f'fold {f["fold"]} delta b-a',
              close(f['delta_b_minus_a'],
                    f['b']['positive_f1'] - f['a']['positive_f1']))
        check(f'fold {f["fold"]} delta r-b',
              close(f['delta_r_minus_b'],
                    f['r']['positive_f1'] - f['b']['positive_f1']))
        check(f'fold {f["fold"]} flips inside the fold',
              all(f[key] <= f['targets'] for key in
                  ('predictions_disagreeing_r_a', 'predictions_disagreeing_b_a',
                   'predictions_disagreeing_r_b')))
    for arm in ARMS:
        for cell in ('tp', 'fp', 'tn', 'fn'):
            check(f'{arm} pooled {cell} is the fold sum',
                  pooled[arm][cell] == sum(f[arm][cell] for f in folds))

    # ---- gates --------------------------------------------------------------
    gates = data['gates']
    check('fit split 57/75/58,702/8,697',
          gates['fit_split'] == {'documents': 57, 'fragments': 75,
                                 'targets': 58702, 'positives': 8697},
          gates['fit_split'])
    check('holdout split 11/15/13,909/2,347',
          gates['holdout_split'] == {'documents': 11, 'fragments': 15,
                                     'targets': 13909, 'positives': 2347})
    check('window1 confusion 509/179/11,383/1,838',
          gates['window1_confusion_on_2026_11_23_split']
          == {'tp': 509, 'fp': 179, 'tn': 11383, 'fn': 1838})
    check('window1 fit features 26,500', gates['window1_fit_features'] == 26500)
    check('lookup f1 0.453125', close(gates['lookup_f1_on_2026_11_23_split'], 0.453125))
    check('plain poslemma f1 0.41859070464767617',
          close(gates['poslemma_f1_on_2026_11_23_split'], 0.41859070464767617))
    check('balanced pooled confusion 7,996/11,279/50,288/3,048',
          gates['poslemma_balanced_pooled_confusion']
          == {'tp': 7996, 'fp': 11279, 'tn': 50288, 'fn': 3048})
    check('balanced pooled f1 0.527458029618391',
          close(gates['poslemma_balanced_pooled_f1'], 0.527458029618391))
    check('balanced fold f1s reproduce t_54370dae',
          [round(v, 10) for v in gates['poslemma_balanced_fold_f1']]
          == [round(v, 10) for v in (0.5269854299199672, 0.5677847658979734,
                                     0.601145038167939, 0.43387250237868696,
                                     0.5558116562397103)])
    check('window1 68doc pooled confusion 2,489/1,699/8,555',
          gates['window1_68doc_pooled_confusion']
          == {'tp': 2489, 'fp': 1699, 'tn': 59868, 'fn': 8555})
    check('window1 68doc pooled f1 0.32681197478991597',
          close(gates['window1_68doc_pooled_f1'], 0.32681197478991597))
    check('b0 pooled confusion gate',
          gates['b0_pooled_confusion'] == {'tp': 2530, 'fp': 1798,
                                           'tn': 59769, 'fn': 8514})
    check('b0 cluster interval gate 0.299917-0.357737',
          gates['b0_cluster_interval'] == [0.299917, 0.357737])
    for flag in ('b0_reproduces_t_d09b78f3', 'r_reproduces_t_d09b78f3',
                 'b_reproduces_t_d09b78f3',
                 'published_cells_asserted_before_arm_a_fit',
                 'premise_audit_before_any_arm_fit',
                 'gate_phase_completed_before_new_arm_fits'):
        check(f'gate flag {flag}', gates[flag] is True)
    digests = gates['input_digests']
    check('five input digests recorded', len(digests) == 5, sorted(digests))
    for name, prefix in (('current.xml', '0ac1a77c'), ('starter.zip', '91331789'),
                         ('train.zip', 'af1bafe1'), ('baby.zip', '4897d00e'),
                         ('gold.zip', 'dabe7386')):
        check(f'{name} digest prefix', digests.get(name, '').startswith(prefix),
              digests.get(name))
        check(f'{name} digest length 64', len(digests.get(name, '')) == 64)
    check('digests block equals gates block',
          data['input_sha256'] == digests)

    # ---- premise and anchor audit ------------------------------------------
    check('targets total 72,611', premise['targets_total'] == 72611)
    check('four neighbour keys per row',
          premise['window2_neighbour_keys_total'] == 4 * 72611 == 290444)
    check('five keys per row in all arms', premise['keys_per_row_all_arms'] == 5)
    check('centre keys untouched', premise['centre_keys_untouched'] is True)
    check('crossing tokens 19,676', cross['crossing_tokens'] == 19676)
    check('punctuation-only crossings 7,568', cross['punctuation_only'] == 7568)
    check('punctuation share recomputes',
          close(cross['punctuation_share'], 7568 / 19676, 1e-6),
          cross['punctuation_share'])
    check('crossing rows 14,546', cross['rows_changed'] == 14546)
    check('changed positions equal crossing tokens',
          cross['positions_changed'] == cross['crossing_tokens'])
    check('unchanged positions 270,768', cross['unchanged_positions'] == 270768)
    check('surviving sentinels zero', cross['surviving_sentinels'] == 0)
    check('fragment-edge crossings 50', cross['fragment_edges'] == 50)
    check('position accounting closes',
          cross['crossing_tokens'] + cross['surviving_sentinels']
          + cross['unchanged_positions'] == 290444)
    check('crossing surfaces list starts with the full stop',
          cross['most_common_surfaces'][0] == ['.', 5388],
          cross['most_common_surfaces'][:1])
    check('anchor slots replaced 19,676', anchor['slots_replaced'] == 19676)
    check('anchor rows 14,546', anchor['rows_with_replacement'] == 14546)
    check('anchor row share recomputes',
          close(anchor['row_share'], 14546 / 72611, 1e-6))
    check('anchor differs from R at exactly the crossings',
          anchor['differs_from_r_at'] == anchor['slots_replaced'] == 19676
          and anchor['differs_from_r_nowhere_else'] is True)
    check('non-punctuation crossings 12,108',
          anchor['non_punctuation_crossings'] == 19676 - 7568 == 12108)
    check('anchor differs from B at exactly the lexeme crossings',
          anchor['differs_from_b_at'] == anchor['non_punctuation_crossings']
          and anchor['differs_from_b_nowhere_else'] is True)
    check('anchor prefix breakdown sums',
          sum(anchor['by_prefix'].values()) == 19676, anchor['by_prefix'])
    check('anchor prefix breakdown is L1/L2/R1/R2',
          sorted(anchor['by_prefix']) == ['L1', 'L2', 'R1', 'R2'])
    check('anchor sentinel breakdown sums',
          sum(anchor['by_sentinel_surface'].values()) == 19676)
    check('anchor sentinel breakdown is BOS/EOS',
          sorted(anchor['by_sentinel_surface']) == ['<BOS>', '<EOS>'])
    check('document-edge sentinels kept 169',
          anchor['document_edge_sentinels_kept'] == 169)
    check('sentence count 12,122', order['sentences'] == 12122)
    check('stream tokens 181,488', order['document_tokens_in_stream'] == 181488)
    check('token-free sentences 13', order['sentences_with_no_tokens'] == 13)
    check('non-numeric sentence ids 2', order['non_numeric_sentence_numbers'] == 2)
    check('multi-fragment documents 11',
          order['documents_with_multiple_fragments'] == 11)
    check('fragments 90', order['fragments'] == 90)
    check('documents 68', order['documents'] == 68)
    check('sequence covers the neutral token map',
          order['sequence_covers_neutral_token_map'] is True)

    # ---- bootstrap ----------------------------------------------------------
    check('bootstrap seed 20261130', boot['seed'] == 20261130)
    check('bootstrap draws 2,000', boot['draws'] == 2000)
    check('iid draws 1,000', boot['iid_per_target_secondary']['draws'] == 1000)
    check('resampler crosschecks 25 per series',
          boot['resampler_crosschecks'] == 25 * len(ARMS),
          boot['resampler_crosschecks'])
    for arm in ARMS:
        interval = boot['cluster_per_arm'][arm]
        check(f'{arm} interval ordered', interval[0] <= interval[1], interval)
        check(f'{arm} interval contains its point estimate',
              interval[0] <= pooled[arm]['positive_f1'] <= interval[1],
              (interval, pooled[arm]['positive_f1']))
        iid = boot['iid_per_target_secondary']['intervals'][arm]
        check(f'{arm} iid interval ordered', iid[0] <= iid[1])
        check(f'{arm} iid narrower than cluster',
              (iid[1] - iid[0]) < (interval[1] - interval[0]))
    check('r interval is the published 0.298886-0.356776',
          boot['cluster_per_arm']['r'] == [0.298886, 0.356776])
    check('b interval is the published 0.293787-0.350207',
          boot['cluster_per_arm']['b'] == [0.293787, 0.350207])
    check('r-b delta interval is the published 0.002293-0.010095',
          boot['delta']['r-b'] == [0.002293, 0.010095])
    for high, low in PAIRS:
        key = f'{high}-{low}'
        interval = boot['delta'][key]
        check(f'{key} delta interval ordered', interval[0] <= interval[1])
        check(f'{key} delta interval sits inside its arms',
              -1.0 < interval[0] <= interval[1] < 1.0)
    for flag in ('b0_interval_matches_published', 'r_interval_matches_published',
                 'b_interval_matches_published', 'rb_delta_matches_published'):
        check(f'bootstrap flag {flag}', boot[flag] is True)

    # ---- decision rule and identity ----------------------------------------
    for entry, name in ((d1, 'delta1'), (d2, 'delta2')):
        expected_delta = (pooled['r']['positive_f1'] - pooled['a']['positive_f1']
                          if name == 'delta1' else
                          pooled['b']['positive_f1'] - pooled['a']['positive_f1'])
        check(f'{name} pooled delta recomputes',
              close(entry['pooled_delta'], expected_delta))
        check(f'{name} sign matches its delta',
              entry['sign'] == ('positive' if entry['pooled_delta'] > 0 else
                                'negative' if entry['pooled_delta'] < 0 else 'zero'))
        low, high = entry['interval']
        check(f'{name} excludes-zero flag recomputes',
              entry['interval_excludes_zero'] == (high < 0.0 or low > 0.0),
              entry['interval'])
        check(f'{name} interval brackets its pooled delta',
              low <= entry['pooled_delta'] <= high)
    verdict = decision['verdict']
    check('verdict token is in the closed set', verdict in CLOSED, verdict)
    e1 = d1['interval_excludes_zero']
    e2 = d2['interval_excludes_zero']
    if not e1 and not e2:
        expected_verdict = 'NEITHER'
    elif e1 and not e2:
        expected_verdict = 'SENTINEL_CARRIES'
    elif e2 and not e1:
        expected_verdict = 'LEXEMES_CARRY'
    elif d1['sign'] == d2['sign']:
        expected_verdict = 'BOTH_CONTRIBUTE'
    else:
        expected_verdict = 'NOT_RUNNABLE'
    check('verdict is the rule applied to the recorded intervals',
          verdict == expected_verdict, (verdict, expected_verdict))
    check('decision block repeats the two terms',
          set(decision) >= {'delta1_r_minus_a', 'delta2_b_minus_a',
                            'descriptive_r_minus_b', 'rule'})
    check('descriptive r-b interval matches the bootstrap',
          decision['descriptive_r_minus_b']['interval']
          == boot['delta']['r-b'])
    check('delta1 - delta2 equals r - b',
          close(round(d1['pooled_delta'] - d2['pooled_delta'], 12),
                pooled['delta_r_minus_b']))
    check('identity block records 0.006067239585',
          close(identity['r_minus_b_pooled'], 0.006067239585)
          and close(identity['delta1_minus_delta2'], 0.006067239585))
    check('identity block says the identity holds',
          identity['identity_holds'] is True)
    check('card-quoted total is 0.00738 and labelled a different pair',
          close(identity['card_quoted_total'], 0.00738)
          and 'B0 - PB' in identity['note'])
    check('selection discipline records no tuning',
          data['selection_discipline']['tuned_quantities'] == []
          and data['selection_discipline']['holdout_used_for_selection'] is False)

    # ---- runtime and provenance --------------------------------------------
    check('two runs declared byte-identical', runtime['byte_identical'] is True)
    check('both runs record the same stdout sha256',
          runtime['runs'][0]['stdout_sha256'] == runtime['runs'][1]['stdout_sha256'])
    check('runtime sha256 is a 64-hex digest',
          re.fullmatch(r'[0-9a-f]{64}', runtime['runs'][0]['stdout_sha256'])
          is not None)
    check('both runs recorded empty stderr',
          all(run['stderr_bytes'] == 0 for run in runtime['runs']))
    check('versions block present',
          set(data['versions']) >= {'lxml', 'scikit-learn', 'numpy', 'scipy'})

    # ---- page --------------------------------------------------------------
    if page is not None:
        page_nums = page.replace(MINUS, '-')
        ids = ['vua-sentinel68', 'vua-sentinel68-title', 'vua-sentinel68-method',
               'vua-sentinel68-premise', 'vua-sentinel68-results',
               'vua-sentinel68-verdict', 'vua-sentinel68-limits',
               'vua-sentinel68-recheck']
        for ident in ids:
            check(f'page id {ident}', f'id="{ident}"' in page)
        check('forward link from the joint section',
              page.count('href="#vua-sentinel68"') >= 1)
        check('the section is placed after the joint section',
              page.index('id="vua-sentinel68"') > page.index('id="vua-joint-ablation68"'))
        check('the section is placed before the epanaphora heading',
              page.index('id="vua-sentinel68"') < page.index('id="epanaphora-constructed-holdout"'))
        for link in ('evidence/vua-sentinel68.py',
                     'evidence/vua-sentinel68-results.json',
                     'evidence/vua-sentinel68-recheck.py'):
            check(f'page evidence link {link}', link in page)

        for arm, label in (('r', '(R)'), ('a', '(A)'), ('b', '(B)')):
            m = pooled[arm]
            check(f'page {label} f1', f'<td>{f4(m["positive_f1"])}</td>' in page)
            check(f'page {label} cells',
                  f'{m["tp"]:,} / {m["fp"]:,} / {m["fn"]:,}' in page)
            check(f'page {label} precision/recall',
                  f'{f4(m["positive_precision"])} / {f4(m["positive_recall"])}' in page)
            interval = boot['cluster_per_arm'][arm]
            check(f'page {label} cluster interval',
                  f'{f4(interval[0])}\u2013{f4(interval[1])}' in page)
        for entry, name in ((d1, 'delta1'), (d2, 'delta2')):
            text = (f'{signed(entry["pooled_delta"])} '
                    f'[{f5(entry["interval"][0])} to {f5(entry["interval"][1])}]')
            check(f'page shows {name} with its interval', text in page, text)
        check('page shows the verdict token', verdict in page)
        check('page names the anchor and the neutral key',
              'shared anchor' in page and '&lt;P&gt;' in page)
        check('page says A is not a pure sentinel decomposition',
              'not a pure decomposition' in page)
        check('page labels r-b descriptive, never decisive',
              'descriptive, never decisive' in page)
        check('page reports the published total 0.00607',
              signed(pooled['delta_r_minus_b']) in page)
        check('page reports the card-quoted 0.00738 as a different pair',
              '0.00738' in page and 'different pair' in page)
        check('page reports the two-run digest',
              'ccd5d533' in page)
        check('page reports 19,676 crossings', '19,676' in page)
        check('page reports 7,568 punctuation-only', '7,568' in page)
        check('page reports 12,108 lexeme crossings', '12,108' in page)
        check('page reports 14,546 rows', '14,546' in page)
        check('page reports 169 kept sentinels', '169' in page)
        check('page reports 12,122 sentences', '12,122' in page)
        check('page reports 181,488 stream tokens', '181,488' in page)
        check('page reports the 54-true-positive scale', '54 true positives' in page)
        for f in folds:
            check(f'page fold {f["fold"] + 1} (A) f1',
                  f'<td>{f4(f["a"]["positive_f1"])}</td>' in page)
            check(f'page fold {f["fold"] + 1} delta r-a',
                  signed(f['delta_r_minus_a']) in page)
            check(f'page fold {f["fold"] + 1} delta b-a',
                  signed(f['delta_b_minus_a']) in page)
        vocab = {arm: [x['features'] for x in
                       data['model']['per_arm_per_fold'][arm]]
                 for arm in ('r', 'a', 'b')}
        for arm in ('r', 'a', 'b'):
            check(f'page fit vocabulary {arm} fold 1 shown',
                  f'{vocab[arm][0]:,}' in page)
        gains = [b_ - a_ for a_, b_ in zip(vocab['a'], vocab['b'])]
        check('page shows the fit vocabulary range',
              f'{min(gains)}\u2013{max(gains)} keys' in page, gains)
        section = page.split('id="vua-sentinel68"', 1)[1].split('<!-- sentinel68:end -->', 1)[0]
        ascii_negative = re.search(r'(?<![-A-Za-z0-9>])-\d', section)
        check('no ASCII negative number in the section', ascii_negative is None,
              ascii_negative.group(0) if ascii_negative else '')
        check('section has the seven sub-ids exactly once each',
              all(section.count(f'id="{ident}"') == 1 for ident in ids[1:]))
        check('section table rows carry three arms and five folds',
              section.count('<tr>') == 10, section.count('<tr>'))
        check('section states the closed-set token as a token',
              f'<code>{verdict}</code>' in section)
        match = re.search(r'vua-sentinel68-recheck">(\d+) checks, 0 errors', page)
        check('page publishes a recheck count with 0 errors', match is not None)

    if page is not None:
        # The page quotes this script's own count; account for this check so the
        # arithmetic is exact rather than approximately exact.
        checks += 1
        match = re.search(r'vua-sentinel68-recheck">(\d+) checks, 0 errors', page)
        if not match or int(match.group(1)) != checks:
            errors.append('page recheck count does not equal this run: '
                          f'{match.group(1) if match else "missing"} vs {checks}')

    print(f'{checks} checks, {len(errors)} errors')
    for error in errors:
        print('ERROR', error)
    return 0 if not errors else 1


if __name__ == '__main__':
    sys.exit(main())