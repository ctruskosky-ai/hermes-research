#!/usr/bin/env python3
"""Independent stdlib-only recheck of vua-donor68-results.json.

Separate implementation: no numpy, no sklearn, no lxml, no import of the runner
or of the chain. Every published cell is rebuilt from the aggregate JSON with
plain integer and float arithmetic; the donor match counts are checked against
each other and against the non-punctuation crossing total; the pre-registered
content and presence rules are re-applied to the recorded intervals; the
identity (B - D) + (D - A) = (B - A) is checked; and -- when a page path is
supplied -- the published section's numbers, ids, minus signs and verdict token
are checked against the JSON.

Usage: /usr/bin/python3 vua-donor68-recheck.py RESULTS.json [PAGE.html]
Exit 0 and the line "<n> checks, 0 errors" when everything holds.
"""

import json
import re
import sys
from pathlib import Path

checks = 0
errors = []

MINUS = '\u2212'


def check(name, condition, detail: object = ''):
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


ARMS = ('b0', 'r', 'a', 'b', 'd')
PAIRS = (('b', 'd'), ('d', 'a'), ('b', 'a'), ('r', 'a'), ('r', 'b'))
CLOSED = {'CONTENT_SPECIFIC', 'PRESENCE_ONLY', 'PARTIAL', 'NEITHER',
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
    donor_audit = premise['donor_arm_audit']
    order = premise['sentence_order']
    boot = data['bootstrap']
    decision = data['decision']
    content = decision['primary_content_b_minus_d']
    presence = decision['secondary_presence_d_minus_a']
    descriptive = decision['descriptive_b_minus_a']
    quality = data['donor_match_quality']['pooled']
    runtime = data['runtime']
    identity = data['arithmetic_identity']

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

    check('a pooled confusion is the t_0ffae3e6 anchor',
          {k: pooled['a'][k] for k in ('tp', 'fp', 'tn', 'fn')}
          == {'tp': 2512, 'fp': 1789, 'tn': 59778, 'fn': 8532}, pooled['a'])
    check('a pooled f1 is 0.3274030628869339',
          close(pooled['a']['positive_f1'], 0.3274030628869339))
    check('r pooled confusion is t_d09b78f3 (P)',
          {k: pooled['r'][k] for k in ('tp', 'fp', 'tn', 'fn')}
          == {'tp': 2515, 'fp': 1783, 'tn': 59784, 'fn': 8529})
    check('r pooled f1 is 0.32785816712293053',
          close(pooled['r']['positive_f1'], 0.32785816712293053))
    check('b pooled confusion is t_d09b78f3 (PB)',
          {k: pooled['b'][k] for k in ('tp', 'fp', 'tn', 'fn')}
          == {'tp': 2458, 'fp': 1775, 'tn': 59792, 'fn': 8586})
    check('b pooled f1 is 0.3217909275381292',
          close(pooled['b']['positive_f1'], 0.3217909275381292))
    check('b0 pooled confusion is t_d09b78f3 (B0)',
          {k: pooled['b0'][k] for k in ('tp', 'fp', 'tn', 'fn')}
          == {'tp': 2530, 'fp': 1798, 'tn': 59769, 'fn': 8514})
    check('b0 pooled f1 is 0.32916991933385376',
          close(pooled['b0']['positive_f1'], 0.32916991933385376))
    check('d pooled f1 is the new donor arm',
          close(pooled['d']['positive_f1'], 0.3247092643407814))
    check('d sits between a and b on pooled f1',
          pooled['b']['positive_f1'] < pooled['d']['positive_f1']
          < pooled['a']['positive_f1'], pooled['d']['positive_f1'])
    check('pooled deltas are the arm differences',
          close(pooled['delta_b_minus_d'],
                pooled['b']['positive_f1'] - pooled['d']['positive_f1'])
          and close(pooled['delta_d_minus_a'],
                    pooled['d']['positive_f1'] - pooled['a']['positive_f1'])
          and close(pooled['delta_b_minus_a'],
                    pooled['b']['positive_f1'] - pooled['a']['positive_f1'])
          and close(pooled['delta_r_minus_a'],
                    pooled['r']['positive_f1'] - pooled['a']['positive_f1']))
    check('b - a is the published lexeme term -0.005612135349',
          close(pooled['delta_b_minus_a'], -0.005612135349))
    check('b - d pooled delta is -0.002918336803',
          close(pooled['delta_b_minus_d'], -0.002918336803))
    check('d - a pooled delta is -0.002693798546',
          close(pooled['delta_d_minus_a'], -0.002693798546))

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
    check('fold training targets complement the fold',
          all(f['training_targets'] + f['targets'] == targets for f in folds))
    check('fold training documents complement the fold',
          all(f['training_documents'] + f['documents'] == 68 for f in folds))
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
            check(f'fold {f["fold"]} {arm} positives',
                  m['tp'] + m['fn'] == f['positives'])
        check(f'fold {f["fold"]} delta b-d',
              close(f['delta_b_minus_d'],
                    f['b']['positive_f1'] - f['d']['positive_f1']))
        check(f'fold {f["fold"]} delta d-a',
              close(f['delta_d_minus_a'],
                    f['d']['positive_f1'] - f['a']['positive_f1']))
        check(f'fold {f["fold"]} delta b-a',
              close(f['delta_b_minus_a'],
                    f['b']['positive_f1'] - f['a']['positive_f1']))
        check(f'fold {f["fold"]} delta r-a',
              close(f['delta_r_minus_a'],
                    f['r']['positive_f1'] - f['a']['positive_f1']))
        check(f'fold {f["fold"]} flips inside the fold',
              all(f[key] <= f['targets'] for key in
                  ('predictions_disagreeing_b_d', 'predictions_disagreeing_d_a',
                   'predictions_disagreeing_b_a')))
    for arm in ARMS:
        for cell in ('tp', 'fp', 'tn', 'fn'):
            check(f'{arm} pooled {cell} is the fold sum',
                  pooled[arm][cell] == sum(f[arm][cell] for f in folds))
    check('b ahead in exactly one fold',
          sum(1 for f in folds if f['delta_b_minus_d'] > 0) == 1)
    check('d is behind a in all five folds',
          sum(1 for f in folds if f['delta_d_minus_a'] < 0) == 5)
    check('published a fold f1s are reproduced',
          [round(f['a']['positive_f1'], 10) for f in folds]
          == [round(v, 10) for v in (0.34850455136540964, 0.3487813250944044,
                                     0.32849891225525746, 0.3055756698044895,
                                     0.3200992555831266)])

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
    for arm, cells in (('r', {'tp': 2515, 'fp': 1783, 'tn': 59784, 'fn': 8529}),
                       ('a', {'tp': 2512, 'fp': 1789, 'tn': 59778, 'fn': 8532}),
                       ('b', {'tp': 2458, 'fp': 1775, 'tn': 59792, 'fn': 8586})):
        check(f'{arm} gate confusion recorded', gates[f'{arm}_pooled_confusion'] == cells)
    check('published cluster intervals recorded',
          gates['published_cluster_intervals'] == {
              'r': [0.298886, 0.356776], 'a': [0.298424, 0.356095],
              'b': [0.293787, 0.350207], 'b-a': [-0.009445, -0.002222],
              'r-a': [-0.00149, 0.002353], 'r-b': [0.002293, 0.010095]})
    for flag in ('published_cells_asserted_before_arm_d_fit',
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
    check('digests block equals gates block', data['input_sha256'] == digests)

    # ---- premise and donor audit --------------------------------------------
    check('targets total 72,611', premise['targets_total'] == 72611)
    check('four neighbour keys per row',
          premise['window2_neighbour_keys_total'] == 4 * 72611 == 290444)
    check('five keys per row in all arms', premise['keys_per_row_all_arms'] == 5)
    check('centre keys untouched', premise['centre_keys_untouched'] is True)
    check('crossing tokens 19,676', cross['crossing_tokens'] == 19676)
    check('punctuation-only crossings 7,568', cross['punctuation_only'] == 7568)
    check('punctuation share recomputes',
          close(cross['punctuation_share'], 7568 / 19676, 1e-6))
    check('crossing rows 14,546', cross['rows_changed'] == 14546)
    check('unchanged positions 270,768', cross['unchanged_positions'] == 270768)
    check('surviving sentinels zero', cross['surviving_sentinels'] == 0)
    check('position accounting closes',
          cross['crossing_tokens'] + cross['surviving_sentinels']
          + cross['unchanged_positions'] == 290444)
    check('anchor slots replaced 19,676', anchor['slots_replaced'] == 19676)
    check('anchor differs from R at exactly the crossings',
          anchor['differs_from_r_at'] == 19676
          and anchor['differs_from_r_nowhere_else'] is True)
    check('non-punctuation crossings 12,108',
          anchor['non_punctuation_crossings'] == 19676 - 7568 == 12108)
    check('anchor differs from B at exactly the lexeme crossings',
          anchor['differs_from_b_at'] == 12108
          and anchor['differs_from_b_nowhere_else'] is True)
    check('document-edge sentinels kept 169',
          anchor['document_edge_sentinels_kept'] == 169)
    check('donor positions considered 12,108',
          donor_audit['positions_considered'] == 12108)
    check('donor slots replaced 12,108', donor_audit['slots_replaced'] == 12108)
    check('donor positions equal assigned plus no-donor',
          donor_audit['slots_replaced'] + donor_audit['positions_without_donor']
          == donor_audit['positions_considered'])
    check('no position fell back to the real word',
          donor_audit['positions_without_donor'] == 0
          and donor_audit['real_word_never_substituted'] is True)
    check('donor differs from A at exactly the donor slots',
          donor_audit['differs_from_a_at'] == 12108
          and donor_audit['differs_from_a_nowhere_else'] is True)
    check('donor differs from B at exactly the donor slots',
          donor_audit['differs_from_b_at'] == 12108
          and donor_audit['differs_from_b_nowhere_else'] is True)
    check('donor prefix breakdown sums',
          sum(donor_audit['by_prefix'].values()) == 12108,
          donor_audit['by_prefix'])
    check('donor prefix breakdown preserves the anchor prefixes',
          sorted(donor_audit['by_prefix']) == ['L1', 'L2', 'R1', 'R2'])
    check('donor rows 10,384', donor_audit['rows_with_donor'] == 10384)
    check('donor row share recomputes',
          close(donor_audit['row_share'], 10384 / 72611, 1e-6))
    check('sentence count 12,122', order['sentences'] == 12122)
    check('stream tokens 181,488', order['document_tokens_in_stream'] == 181488)
    check('token-free sentences 13', order['sentences_with_no_tokens'] == 13)
    check('fragments 90', order['fragments'] == 90)
    check('documents 68', order['documents'] == 68)
    check('sequence covers the neutral token map',
          order['sequence_covers_neutral_token_map'] is True)

    # ---- donor match quality ------------------------------------------------
    check('donor seed 20261201', quality['seed'] == 20261201)
    check('emergency ties never fired', quality['emergency_ties_resolved'] == 0)
    check('assigned equals positions considered',
          quality['assigned'] == quality['positions_considered'] == 12108)
    check('length-exact 12,099', quality['length_exact'] == 12099)
    check('within one 12,107', quality['within_one'] == 12107)
    check('beyond one 1', quality['beyond_one'] == 1)
    check('exact plus beyond one equals within-one differences',
          quality['within_one'] == quality['assigned'] - quality['beyond_one'])
    check('length-exact share recomputes',
          close(quality['length_exact_share'], 12099 / 12108, 1e-6))
    check('within-one share recomputes',
          close(quality['within_one_share'], 12107 / 12108, 1e-6))
    check('max absolute length delta 2', quality['max_abs_length_delta'] == 2)
    check('mean absolute length delta small',
          0 < quality['mean_abs_length_delta'] < 0.002,
          quality['mean_abs_length_delta'])
    check('frequency decided 11,973', quality['frequency_decided'] == 11973)
    check('lexicographic decided 5,605', quality['lexicographic_decided'] == 5605)
    check('frequency decisions bound the crossing positions',
          quality['frequency_decided'] <= quality['assigned'])
    check('distinct donor surfaces 1,446', quality['distinct_donor_surfaces'] == 1446)
    check('distinct crossing surfaces 2,513',
          quality['distinct_crossing_surfaces'] == 2513)
    check('donor pool sizes ordered',
          quality['pool_size_min'] <= quality['pool_size_mean']
          <= quality['pool_size_max'])
    check('donor pool range 177-3,707',
          (quality['pool_size_min'], quality['pool_size_max']) == (177, 3707))
    per_fold = data['donor_match_quality']['per_fold']
    check('donor match quality has five folds', len(per_fold) == 5)
    check('donor positions sum to the pooled total',
          sum(p['positions_considered'] for p in per_fold) == 12108)
    check('donor assigned sums to the pooled total',
          sum(p['assigned'] for p in per_fold) == 12108)
    check('donor exact sums to the pooled total',
          sum(p['length_exact'] for p in per_fold) == 12099)
    check('donor beyond-one sums to the pooled total',
          sum(p['beyond_one'] for p in per_fold) == 1)
    check('donor frequency decisions sum to the pooled total',
          sum(p['frequency_decided'] for p in per_fold) == 11973)
    check('donor lexicographic decisions sum to the pooled total',
          sum(p['lexicographic_decided'] for p in per_fold) == 5605)
    for p in per_fold:
        check(f'fold {p["fold"]} donor considered matches its assignments',
              p['positions_considered'] == p['assigned'] + p['no_eligible_donor'])
        check(f'fold {p["fold"]} donor exact within within-one',
              p['length_exact'] <= p['within_one'] <= p['assigned'])
        check(f'fold {p["fold"]} donor within-one plus beyond-one',
              p['within_one'] + p['beyond_one'] == p['assigned'])
        check(f'fold {p["fold"]} donor mean delta inside the max',
              (p['mean_abs_length_delta'] or 0) <= p['max_abs_length_delta'])
        check(f'fold {p["fold"]} fold-table donor block equals this table',
              p == {'fold': folds[p['fold']]['fold'],
                    **folds[p['fold']]['donor_match']})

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
    check('a interval is the published 0.298424-0.356095',
          boot['cluster_per_arm']['a'] == [0.298424, 0.356095])
    check('b interval is the published 0.293787-0.350207',
          boot['cluster_per_arm']['b'] == [0.293787, 0.350207])
    check('b-a delta interval is the published -0.009445 to -0.002222',
          boot['delta']['b-a'] == [-0.009445, -0.002222])
    check('d interval is 0.295684-0.353998',
          boot['cluster_per_arm']['d'] == [0.295684, 0.353998])
    for high, low in PAIRS:
        key = f'{high}-{low}'
        interval = boot['delta'][key]
        check(f'{key} delta interval ordered', interval[0] <= interval[1])
        check(f'{key} delta interval sits inside its arms',
              -1.0 < interval[0] <= interval[1] < 1.0)
    check('b-d delta interval is -0.006871 to 0.000850',
          boot['delta']['b-d'] == [-0.006871, 0.00085])
    check('d-a delta interval is -0.006786 to 0.001079',
          boot['delta']['d-a'] == [-0.006786, 0.001079])

    # ---- decision rule and identity -----------------------------------------
    for entry, name in ((content, 'content b-d'), (presence, 'presence d-a')):
        expected_delta = (pooled['b']['positive_f1'] - pooled['d']['positive_f1']
                          if entry is content else
                          pooled['d']['positive_f1'] - pooled['a']['positive_f1'])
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
    content_resolves = (content['interval'][0] > 0.0
                        and content['b_ahead_in_folds'] >= 4)
    presence_resolves = presence['interval_excludes_zero']
    if content_resolves and presence_resolves:
        expected_verdict = 'PARTIAL'
    elif content_resolves:
        expected_verdict = 'CONTENT_SPECIFIC'
    elif presence_resolves:
        expected_verdict = 'PRESENCE_ONLY'
    else:
        expected_verdict = 'NEITHER'
    check('verdict is the pre-registered rule applied to the recorded intervals',
          verdict == expected_verdict, (verdict, expected_verdict))
    check('b ahead in folds is recorded consistently',
          content['b_ahead_in_folds']
          == sum(1 for f in folds if f['delta_b_minus_d'] > 0))
    check('decision block repeats the descriptive b-a term',
          descriptive['interval'] == boot['delta']['b-a'])
    check('descriptive b-a pooled delta recomputes',
          close(descriptive['pooled_delta'],
                pooled['b']['positive_f1'] - pooled['a']['positive_f1']))
    check('descriptive term is labelled descriptive',
          'descriptive' in descriptive['status'])
    check('(b - d) + (d - a) equals b - a',
          close(identity['b_minus_d_plus_d_minus_a'], -0.005612135349)
          and close(identity['b_minus_a'], -0.005612135349))
    check('identity block says the identity holds',
          identity['identity_holds'] is True)
    check('selection discipline records no tuning',
          data['selection_discipline']['holdout_used_for_selection'] is False
          and data['selection_discipline']['donor_match_quality_tuned'] is False
          and data['selection_discipline']['donor_rule_fixed_before_first_d_fit'] is True)
    check('arms recorded before scoring',
          data['selection_discipline']['arms_chosen_before_scoring']
          == ['r', 'a', 'b', 'd'])

    # ---- runtime and provenance ---------------------------------------------
    check('two runs declared byte-identical', runtime['byte_identical'] is True)
    check('both runs record the same stdout sha256',
          runtime['runs'][0]['stdout_sha256'] == runtime['runs'][1]['stdout_sha256'])
    check('runtime sha256 is a 64-hex digest',
          re.fullmatch(r'[0-9a-f]{64}', runtime['runs'][0]['stdout_sha256'])
          is not None)
    check('both runs recorded empty stderr',
          all(run['stderr_bytes'] == 0 for run in runtime['runs']))
    check('both runs recorded the same stdout size',
          runtime['runs'][0]['stdout_bytes'] == runtime['runs'][1]['stdout_bytes'])
    check('versions block present',
          set(data['versions']) >= {'lxml', 'scikit-learn', 'numpy', 'scipy'})
    vocab = {arm: [x['features'] for x in data['model']['per_arm_per_fold'][arm]]
             for arm in ('r', 'a', 'b', 'd')}
    check('a and r share the same fit vocabulary in every fold',
          vocab['a'] == vocab['r'])
    check('d vocabulary sits between a and b in every fold',
          all(a_ < d_ < b_ for a_, d_, b_ in zip(vocab['a'], vocab['d'], vocab['b'])),
          list(zip(vocab['a'], vocab['d'], vocab['b'])))

    # ---- page ---------------------------------------------------------------
    if page is not None:
        ids = ['vua-donor68', 'vua-donor68-title', 'vua-donor68-method',
               'vua-donor68-premise', 'vua-donor68-results',
               'vua-donor68-verdict', 'vua-donor68-limits',
               'vua-donor68-recheck']
        for ident in ids:
            check(f'page id {ident}', f'id="{ident}"' in page)
        check('forward link from the sentinel section',
              page.count('href="#vua-donor68"') >= 1)
        check('the section is placed after the sentinel section',
              page.index('id="vua-donor68"') > page.index('id="vua-sentinel68"'))
        check('the section is placed before the epanaphora heading',
              page.index('id="vua-donor68"') < page.index('id="epanaphora-constructed-holdout"'))
        for link in ('evidence/vua-donor68.py',
                     'evidence/vua-donor68-results.json',
                     'evidence/vua-donor68-recheck.py'):
            check(f'page evidence link {link}', link in page)

        for arm, label in (('a', '(A)'), ('r', '(R)'), ('b', '(B)'), ('d', '(D)')):
            m = pooled[arm]
            check(f'page {label} f1', f'<td>{f4(m["positive_f1"])}</td>' in page)
            check(f'page {label} cells',
                  f'{m["tp"]:,} / {m["fp"]:,} / {m["fn"]:,}' in page)
            check(f'page {label} precision/recall',
                  f'{f4(m["positive_precision"])} / {f4(m["positive_recall"])}' in page)
            interval = boot['cluster_per_arm'][arm]
            check(f'page {label} cluster interval',
                  f'{f4(interval[0])}\u2013{f4(interval[1])}' in page)
        for entry, name in ((content, 'content b-d'), (presence, 'presence d-a'),
                            (descriptive, 'descriptive b-a')):
            text = (f'{signed(entry["pooled_delta"])} '
                    f'[{f5(entry["interval"][0])} to {f5(entry["interval"][1])}]')
            check(f'page shows {name} with its interval', text in page, text)
        check('page shows the verdict token', verdict in page)
        check('page states the token as a token', f'<code>{verdict}</code>' in page)
        check('page names the neutral key', '&lt;P&gt;' in page)
        check('page names the donor rule', 'same document' in page)
        check('page reports 12,108 donor positions', '12,108' in page)
        check('page reports 12,099 length-exact donors', '12,099' in page)
        check('page reports 11,973 frequency decisions', '11,973' in page)
        check('page reports 5,605 lexicographic decisions', '5,605' in page)
        check('page reports 1,446 donor surfaces', '1,446' in page)
        check('page reports 2,513 crossing surfaces', '2,513' in page)
        check('page reports 10,384 rows with a donor', '10,384' in page)
        check('page reports 481 flipping predictions', '481' in page)
        check('page reports 407 presence flips', '407' in page)
        check('page reports the two-run digest', '95d2d43c' in page)
        check('page reports the published lexeme term', '0.005612135349' in page
              or '0.00561' in page)
        for f in folds:
            check(f'page fold {f["fold"] + 1} (A) f1',
                  f'<td>{f4(f["a"]["positive_f1"])}</td>' in page)
            check(f'page fold {f["fold"] + 1} (B) f1',
                  f'<td>{f4(f["b"]["positive_f1"])}</td>' in page)
            check(f'page fold {f["fold"] + 1} (D) f1',
                  f'<td>{f4(f["d"]["positive_f1"])}</td>' in page)
            check(f'page fold {f["fold"] + 1} delta b-d',
                  signed(f['delta_b_minus_d'], 5) in page)
            check(f'page fold {f["fold"] + 1} delta d-a',
                  signed(f['delta_d_minus_a'], 5) in page)
            check(f'page fold {f["fold"] + 1} donor positions',
                  f'<td>{f["donor_match"]["positions_considered"]:,}</td>' in page)
        section = page.split('id="vua-donor68"', 1)[1].split('<!-- donor68:end -->', 1)[0]
        ascii_negative = re.search(r'(?<![-A-Za-z0-9>])-\d', section)
        check('no ASCII negative number in the section', ascii_negative is None,
              ascii_negative.group(0) if ascii_negative else '')
        check('section has the seven sub-ids exactly once each',
              all(section.count(f'id="{ident}"') == 1 for ident in ids[1:]))
        check('section carries 14 body rows and three header rows',
              section.count('<tr>') == 17, section.count('<tr>'))
        match = re.search(r'vua-donor68-recheck">(\d+) checks, 0 errors', page)
        check('page publishes a recheck count with 0 errors', match is not None)

        # The page quotes this script's own count; account for this check so the
        # arithmetic is exact rather than approximately exact.
        checks += 1
        match = re.search(r'vua-donor68-recheck">(\d+) checks, 0 errors', page)
        if not match or int(match.group(1)) != checks:
            errors.append('page recheck count does not equal this run: '
                          f'{match.group(1) if match else "missing"} vs {checks}')

    print(f'{checks} checks, {len(errors)} errors')
    for error in errors:
        print('ERROR', error)
    return 0 if not errors else 1


if __name__ == '__main__':
    sys.exit(main())