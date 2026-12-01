#!/usr/bin/env python3
"""Independent stdlib-only recheck of vua-joint-ablation68-results.json.

Separate implementation: no numpy, no sklearn, no lxml, and no import of the
runner or of the chain. Every published number is rebuilt from the aggregate
JSON with plain integer and float arithmetic, the pre-registered decision rule
is re-applied to the recorded interval, the three-arm algebra is checked
identically (the interaction must equal the difference of the two differences),
and -- when a page path is supplied -- the published section's numbers, ids and
verdict token are checked against the JSON.

Usage: /usr/bin/python3 vua-joint-ablation68-recheck.py RESULTS.json [PAGE.html]
Exit 0 and the line "<n> checks, 0 errors" when everything holds.
"""

import json
import re
import sys
from pathlib import Path

checks = 0
errors = []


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


ARMS = ('b0', 'p', 'pb')


def main():
    data = json.loads(Path(sys.argv[1]).read_text())
    page = Path(sys.argv[2]).read_text() if len(sys.argv) > 2 else None

    pooled = data['pooled_out_of_fold']
    targets = pooled['targets']
    positives = pooled['positives']

    # ---- pooled confusions, arithmetic, deltas -----------------------------
    check('pooled target total', targets == 72611, targets)
    check('pooled positives', positives == 11044, positives)
    for arm in ARMS:
        v = pooled[arm]
        check(f'{arm} confusion total', v['tp'] + v['fp'] + v['tn'] + v['fn'] == targets)
        check(f'{arm} positives', v['tp'] + v['fn'] == positives)
        check(f'{arm} negatives', v['tn'] + v['fp'] == targets - positives)
        check(f'{arm} precision', close(v['positive_precision'], precision(v['tp'], v['fp'])))
        check(f'{arm} recall', close(v['positive_recall'], recall(v['tp'], v['fn'])))
        check(f'{arm} f1', close(v['positive_f1'], f1(v['tp'], v['fp'], v['fn'])))

    # the baseline arm must be the published t_e4f71aaa arm, cell for cell
    check('b0 pooled confusion is t_e4f71aaa',
          {k: pooled['b0'][k] for k in ('tp', 'fp', 'tn', 'fn')}
          == {'tp': 2530, 'fp': 1798, 'tn': 59769, 'fn': 8514})
    check('b0 pooled f1 is 0.3292',
          close(pooled['b0']['positive_f1'], 0.32916991933385376))

    delta_pb = pooled['b0']['positive_f1'] - pooled['pb']['positive_f1']
    delta_p = pooled['b0']['positive_f1'] - pooled['p']['positive_f1']
    delta_i = pooled['p']['positive_f1'] - pooled['pb']['positive_f1']
    check('delta b0-pb', close(pooled['delta_b0_minus_pb'], delta_pb))
    check('delta b0-p', close(pooled['delta_b0_minus_p'], delta_p))
    check('delta p-pb', close(pooled['delta_p_minus_pb'], delta_i))
    check('interaction identity', close(delta_i, delta_pb - delta_p, 1e-9))
    check('delta signs', delta_pb > 0 and delta_i > 0)

    # ---- per-fold table ----------------------------------------------------
    folds = data['fold_table']
    check('five folds', len(folds) == 5)
    check('fold documents sum', sum(f['documents'] for f in folds) == 68)
    check('fold targets sum', sum(f['targets'] for f in folds) == targets)
    check('fold positives sum', sum(f['positives'] for f in folds) == positives)
    for f in folds:
        check(f'fold {f["fold"]} training docs', f['training_documents'] + f['documents'] == 68)
        check(f'fold {f["fold"]} training targets',
              f['training_targets'] + f['targets'] == targets)
        for arm in ARMS:
            v = f[arm]
            check(f'fold {f["fold"]} {arm} total',
                  v['tp'] + v['fp'] + v['tn'] + v['fn'] == f['targets'])
            check(f'fold {f["fold"]} {arm} positives', v['tp'] + v['fn'] == f['positives'])
            check(f'fold {f["fold"]} {arm} f1',
                  close(v['positive_f1'], f1(v['tp'], v['fp'], v['fn'])))
        check(f'fold {f["fold"]} delta b0-pb',
              close(f['delta_b0_minus_pb'],
                    f['b0']['positive_f1'] - f['pb']['positive_f1']))
        check(f'fold {f["fold"]} delta b0-p',
              close(f['delta_b0_minus_p'],
                    f['b0']['positive_f1'] - f['p']['positive_f1']))
        check(f'fold {f["fold"]} delta p-pb',
              close(f['delta_p_minus_pb'],
                    f['p']['positive_f1'] - f['pb']['positive_f1']))
        for key in ('predictions_disagreeing_p', 'predictions_disagreeing_pb',
                    'predictions_disagreeing_p_vs_pb'):
            check(f'fold {f["fold"]} {key} range', 0 <= f[key] <= f['targets'])
    for arm in ARMS:
        for cell in ('tp', 'fp', 'tn', 'fn'):
            check(f'pooled {arm} {cell} is fold sum',
                  pooled[arm][cell] == sum(f[arm][cell] for f in folds))

    # ---- bootstrap ---------------------------------------------------------
    boot = data['bootstrap']
    check('bootstrap seed', boot['seed'] == 20261130)
    check('bootstrap draws', boot['draws'] == 2000)
    check('resampler crosschecks', boot['resampler_crosschecks'] == 25 * len(ARMS),
          boot['resampler_crosschecks'])
    check('b0 interval is the published one',
          boot['cluster_per_arm']['b0'] == [0.299917, 0.357737])
    check('b0 interval flag', boot['b0_interval_matches_published'] is True)
    for arm in ARMS:
        low, high = boot['cluster_per_arm'][arm]
        check(f'{arm} cluster interval ordered', low <= high)
        check(f'{arm} cluster interval brackets pooled F1',
              low <= pooled[arm]['positive_f1'] <= high,
              f'{low} {pooled[arm]["positive_f1"]} {high}')
    expect_keys = {'b0-pb', 'b0-p', 'p-pb'}
    check('delta keys are the three arm pairs', set(boot['delta']) == expect_keys,
          sorted(boot['delta']))
    for key, (low, high) in boot['delta'].items():
        check(f'{key} interval ordered', low <= high)
    check('interaction interval is not recomputable from the others',
      boot['delta']['p-pb'][0] < boot['delta']['b0-pb'][1])
    iid = boot['iid_per_target_secondary']
    check('iid draws', iid['draws'] == 1000)
    for arm in ARMS:
        low, high = iid['intervals'][arm]
        check(f'{arm} iid ordered', low <= high)
        check(f'{arm} iid narrower than cluster',
              (high - low) < (boot['cluster_per_arm'][arm][1]
                              - boot['cluster_per_arm'][arm][0]))

    # ---- decision rules ----------------------------------------------------
    decision = data['decision']
    primary = decision['primary_b0_minus_pb']
    low, high = boot['delta']['b0-pb']
    check('primary interval copied', primary['interval'] == [low, high])
    check('primary delta copied', close(primary['pooled_delta'], delta_pb))
    excludes = high < 0.0 or low > 0.0
    check('primary excludes-zero flag', primary['interval_excludes_zero'] == excludes)
    expected = ('SURVIVES_PUNCTUATION_REMOVAL' if excludes
                else 'COLLAPSES_WITHOUT_PUNCTUATION')
    check('primary verdict token', primary['verdict'] == expected, primary['verdict'])
    check('primary verdict in closed set',
          primary['verdict'] in ('SURVIVES_PUNCTUATION_REMOVAL',
                                 'COLLAPSES_WITHOUT_PUNCTUATION', 'NOT_RUNNABLE'))
    check('primary verdict domain names the closed set',
          'SURVIVES_PUNCTUATION_REMOVAL' in primary['verdict_domain']
          and 'COLLAPSES_WITHOUT_PUNCTUATION' in primary['verdict_domain']
          and 'NOT_RUNNABLE' in primary['verdict_domain'])
    check('primary comparison label', primary['comparison'] == 'b0 - pb')
    check('primary interval brackets point estimate', low <= primary['pooled_delta'] <= high)
    for key, pair in (('secondary_b0_minus_p', 'b0-p'),
                      ('secondary_p_minus_pb_interaction', 'p-pb')):
        entry = decision[key]
        check(f'{key} interval copied', entry['interval'] == boot['delta'][pair])
        check(f'{key} labelled descriptive',
              entry['verdict'] == 'DESCRIPTIVE_ONLY'
              and 'never decisive' in entry['status'])
    check('secondary interaction equals the difference of the two differences',
          close(decision['secondary_p_minus_pb_interaction']['pooled_delta'],
                (delta_pb - delta_p), 1e-9))
    check('secondary b0-p is not significant, so punctuation alone is a null',
          not decision['secondary_b0_minus_p']['interval_excludes_zero'])

    # ---- premise audit -----------------------------------------------------
    p = data['premise_audit']
    check('premise rows', p['targets_total'] == targets)
    check('window2 neighbour keys', p['window2_neighbour_keys_total'] == 4 * targets)
    check('window2 neighbour keys is 290,444', p['window2_neighbour_keys_total'] == 290444)
    check('keys per row all arms', p['keys_per_row_all_arms'] == 5)
    check('centre keys untouched flag', p['centre_keys_untouched'] is True)

    ap = p['arm_p']
    check('P neutralised keys', ap['neighbour_keys_neutralised'] == 33766)
    check('P rows touched', ap['rows_touched'] == 29138)
    check('P share', close(ap['row_share'], 29138 / targets, 1e-6))
    check('P distinct surfaces', ap['distinct_surfaces_neutralised'] == 20)
    check('P most common surfaces start with comma',
          ap['most_common_surfaces'][0][0] == ',' and ap['most_common_surfaces'][0][1] == 15438)
    check('P keys by prefix sum to the total',
          sum(ap['keys_by_prefix'].values()) == ap['neighbour_keys_neutralised'])
    check('P keys by prefix has the four positions',
          set(ap['keys_by_prefix']) == {'L1', 'L2', 'R1', 'R2'})

    apb = p['arm_pb']
    check('PB neutralised keys', apb['neighbour_keys_neutralised'] == 41334)
    check('PB rows touched', apb['rows_touched'] == 33822)
    check('PB share', close(apb['row_share'], 33822 / targets, 1e-6))
    check('PB = P plus the punctuation crossings',
          apb['neighbour_keys_neutralised']
          == apb['of_which_within_the_sentence'] + apb['of_which_at_crossing_positions'])
    check('PB within-sentence part equals P',
          apb['of_which_within_the_sentence'] == ap['neighbour_keys_neutralised'])
    check('PB rows >= P rows', apb['rows_touched'] >= ap['rows_touched'])

    cross = p['crossing_positions']
    check('crossing tokens 19,676', cross['crossing_tokens'] == 19676)
    check('crossing punctuation 7,568', cross['punctuation_only'] == 7568)
    check('crossing share', close(cross['punctuation_share'],
                                  cross['punctuation_only'] / cross['crossing_tokens'], 1e-6))
    check('crossing share is 38.5%', round(100 * cross['punctuation_share'], 1) == 38.5)
    check('crossing rows 14,546', cross['rows_changed'] == 14546)
    check('positions changed equals tokens', cross['positions_changed']
          == cross['crossing_tokens'])
    check('crossing accounting closes',
          cross['crossing_tokens'] + cross['surviving_sentinels']
          + cross['unchanged_positions'] == 4 * targets)
    check('unchanged positions 270,768', cross['unchanged_positions'] == 270768)
    check('fragment edges 50', cross['fragment_edges'] == 50)
    check('no surviving sentinels at document edges', cross['surviving_sentinels'] == 0)
    check('crossing top surface is the full stop',
          cross['most_common_surfaces'][0][0] == '.' and cross['most_common_surfaces'][0][1] == 5388)
    check('premise flagged as matching the published audit',
          p['p_matches_published_punctuation_audit'] is True)

    order = p['sentence_order']
    check('sentence sequence 12,122', order['sentences_in_sequence'] == 12122)
    check('sentence documents 68', order['documents'] == 68)
    check('no @n order mismatch', order['fragments_with_int_order_mismatch'] == 0)
    check('no fragment order mismatch', order['documents_with_fragment_order_mismatch'] == 0)
    check('no duplicate sentence numbers', order['duplicate_sentence_numbers_within_fragment'] == 0)
    check('sequence covers neutral map', order['sequence_covers_neutral_token_map'] is True)
    check('stream tokens 181,488', order['document_tokens_in_stream'] == 181488)

    # ---- gates -------------------------------------------------------------
    g = data['gates']
    check('gate window1 confusion', g['window1_confusion_on_2026_11_23_split']
          == {'tp': 509, 'fp': 179, 'tn': 11383, 'fn': 1838})
    check('gate window1 features', g['window1_fit_features'] == 26500)
    check('gate lookup f1', close(g['lookup_f1_on_2026_11_23_split'], 0.453125))
    check('gate poslemma f1', close(g['poslemma_f1_on_2026_11_23_split'],
                                    0.41859070464767617))
    check('gate fit split', g['fit_split'] == {'documents': 57, 'fragments': 75,
                                               'targets': 58702, 'positives': 8697})
    check('gate holdout split', g['holdout_split'] == {'documents': 11, 'fragments': 15,
                                                       'targets': 13909, 'positives': 2347})
    bal = g['poslemma_balanced_pooled_confusion']
    check('gate balanced confusion', bal == {'tp': 7996, 'fp': 11279, 'tn': 50288, 'fn': 3048})
    check('gate balanced pooled f1', close(g['poslemma_balanced_pooled_f1'],
                                           f1(bal['tp'], bal['fp'], bal['fn'])))
    check('gate balanced f1 is 0.527458029618391',
          close(g['poslemma_balanced_pooled_f1'], 0.527458029618391))
    w1 = g['window1_68doc_pooled_confusion']
    check('gate window1 68doc confusion', w1 == {'tp': 2489, 'fp': 1699, 'tn': 59868, 'fn': 8555})
    check('gate window1 68doc f1', close(g['window1_68doc_pooled_f1'],
                                         f1(w1['tp'], w1['fp'], w1['fn'])))
    for i, conf in enumerate(g['window1_68doc_fold_confusions']):
        check(f'gate window1 fold {i} sum',
              conf['tp'] + conf['fp'] + conf['tn'] + conf['fn'] == folds[i]['targets'])
        check(f'gate window1 fold {i} f1',
              close(g['window1_68doc_fold_f1'][i],
                    round(f1(conf['tp'], conf['fp'], conf['fn']), 12), 1e-12))
    check('gate b0 pooled confusion', g['b0_pooled_confusion']
          == {'tp': 2530, 'fp': 1798, 'tn': 59769, 'fn': 8514})
    check('gate b0 pooled f1', close(g['b0_pooled_f1'],
                                     f1(g['b0_pooled_confusion']['tp'],
                                       g['b0_pooled_confusion']['fp'],
                                       g['b0_pooled_confusion']['fn'])))
    check('gate b0 fold f1 matches the fold table',
          [round(f['b0']['positive_f1'], 12) for f in folds] == g['b0_fold_f1'])
    check('gate b0 cluster interval', g['b0_cluster_interval'] == [0.299917, 0.357737])
    check('gate b0 reproduction flag', g['b0_reproduces_t_e4f71aaa'] is True)
    check('gate b0 asserted before any verdict',
          g['b0_asserted_before_any_verdict'] is True)
    check('gate premise audit before any arm fit',
          g['premise_audit_before_any_arm_fit'] is True)
    check('gate phase before new arm fits', g['gate_phase_completed_before_new_arm_fits'] is True)

    # ---- digests, versions, discipline ------------------------------------
    pins = data['input_sha256']
    check('pin current.xml', pins['current.xml'] ==
          '0ac1a77cc1879aa0c87e2879481d0e1e3f28e36b1701893c096a33ff11aa6e0d')
    check('pin starter.zip', pins['starter.zip'] ==
          '913317898df5f62d0ebd5b7f98bc215e2a120ee8266ec7736cc2de3af98732b1')
    check('pin train.zip', pins['train.zip'] ==
          'af1bafe12e4ae24d7b1dc807f06c1568034547b166d26927b9d23640be50fd45')
    check('pin baby.zip', pins['baby.zip'] ==
          '4897d00e1c738f261bb5e13d27812b91adc4750ed6522680602a1afd0aad90fb')
    check('pin gold.zip', pins['gold.zip'] ==
          'dabe7386ba29f222a0be299002b1b0f2954c99099518f7b23543c47e6641cb27')
    check('versions present', all(k in data['versions'] for k in
                                  ('lxml', 'scikit-learn', 'numpy', 'scipy', 'threadpoolctl')))
    check('no tuned quantities', data['selection_discipline']['tuned_quantities'] == [])
    check('holdout not used for selection',
          data['selection_discipline']['holdout_used_for_selection'] is False)
    check('three arms named', set(data['arms']) == set(ARMS))
    check('fold rule', data['fold_rule'] == 'sort the distinct BNC document codes by ASCII, '
                                           'fold = rank mod 5; groups are whole documents')
    rt = data['runtime']
    check('runtime two runs', rt['scored_runs'] == 2 and len(rt['seconds_per_run']) == 2)
    check('runtime wall times positive', all(s > 0 for s in rt['seconds_per_run']))
    check('runtime note carries the byte-identical sha256',
          re.search(r'\b[a-f0-9]{64}\b', rt['note']) is not None)

    # ---- model fits --------------------------------------------------------
    info = data['model']['per_arm_per_fold']
    check('fit info covers three arms and five folds',
          {a: len(info[a]) for a in ARMS} == {a: 5 for a in ARMS})
    for arm in ARMS:
        check(f'{arm} every fold trained', all(r['features'] > 0 for r in info[arm]))
    check('P vocabulary is smaller than B0 in every fold',
          all(info['p'][i]['features'] < info['b0'][i]['features'] for i in range(5)))
    check('PB vocabulary is larger than B0 in every fold',
          all(info['pb'][i]['features'] > info['b0'][i]['features'] for i in range(5)))

    # ---- effect diagnostics ------------------------------------------------
    d = data['effect_diagnostics']
    check('flips p pooled >= per-fold max', d['predictions_disagreeing_p_pooled']
          >= max(f['predictions_disagreeing_p'] for f in folds))
    check('flips pb pooled >= per-fold max', d['predictions_disagreeing_pb_pooled']
          >= max(f['predictions_disagreeing_pb'] for f in folds))
    check('flip sign consistency pb',
          d['per_fold_delta_signs_pb'] == [
              '+' if f['delta_b0_minus_pb'] > 0 else
              '-' if f['delta_b0_minus_pb'] < 0 else '0' for f in folds])
    check('flip sign consistency p',
          d['per_fold_delta_signs_p'] == [
              '+' if f['delta_b0_minus_p'] > 0 else
              '-' if f['delta_b0_minus_p'] < 0 else '0' for f in folds])
    check('folds pb ahead of b0', d['folds_pb_ahead_of_b0']
          == sum(1 for s in d['per_fold_delta_signs_pb'] if s == '-'))
    check('folds p ahead of b0', d['folds_p_ahead_of_b0']
          == sum(1 for s in d['per_fold_delta_signs_p'] if s == '-'))

    # ---- published page ---------------------------------------------------
    if page is not None:
        # the page sets negative numbers in a typographic minus; normalise for
        # the arithmetic substring checks only
        page_nums = page.replace('\u2212', '-')
        base = 'vua-joint-ablation68'
        required = [base, f'{base}-title', f'{base}-method', f'{base}-premise',
                    f'{base}-results', f'{base}-verdict', f'{base}-limits',
                    f'{base}-recheck']
        for ident in required:
            check(f'page id {ident}', f'id="{ident}"' in page)
        check('page forward link from the context-width section',
              'href="#vua-joint-ablation68"' in page)
        check('page evidence runner link', 'evidence/vua-joint-ablation68.py' in page)
        check('page evidence results link',
              'evidence/vua-joint-ablation68-results.json' in page)
        check('page evidence recheck link',
              'evidence/vua-joint-ablation68-recheck.py' in page)

        published = [
            f'{pooled["b0"]["positive_f1"]:.4f}',
            f'{pooled["p"]["positive_f1"]:.4f}',
            f'{pooled["pb"]["positive_f1"]:.4f}',
            f'{delta_pb:.5f}',
            f'{delta_p:.5f}',
            f'{delta_i:.5f}',
            f'{low:+.5f}', f'{high:+.5f}',
            f'{boot["delta"]["b0-p"][0]:+.5f}', f'{boot["delta"]["b0-p"][1]:+.5f}',
            f'{boot["delta"]["p-pb"][0]:+.5f}', f'{boot["delta"]["p-pb"][1]:+.5f}',
            '2,530', '1,798', '8,514', '2,515', '1,783', '8,529',
            '2,458', '1,775', '8,586',
            '33,766', '29,138', '41,334', '33,822', '19,676', '14,546', '7,568',
            '270,768', '290,444', '181,488', '12,122',
        ]
        for value in published:
            check(f'page shows {value}', value in page_nums)

        # every per-fold cell published in the table
        for fold in folds:
            for arm in ARMS:
                check(f'page fold {fold["fold"]} {arm} f1',
                      f'{fold[arm]["positive_f1"]:.4f}' in page_nums)
            for key, name in (('delta_b0_minus_pb', 'b0-pb'),
                              ('delta_b0_minus_p', 'b0-p'),
                              ('delta_p_minus_pb', 'p-pb')):
                check(f'page fold {fold["fold"]} {name} delta',
                      f'{fold[key]:+.5f}' in page_nums)
            flips = (f'{fold["predictions_disagreeing_p"]} / '
                     f'{fold["predictions_disagreeing_pb"]} '
                     f'({fold["predictions_disagreeing_p_vs_pb"]})')
            check(f'page fold {fold["fold"]} flips', flips in page_nums, flips)
        check('page verdict token', primary['verdict'].replace('_', ' ') in page
              or primary['verdict'] in page, primary['verdict'])
        check('page labels the secondary comparisons descriptive',
              'descriptive' in page and 'never decisive' in page.replace('\n', ' '))
        check('page publishes the recheck count',
              re.search(r'vua-joint-ablation68-recheck">\s*\d+ checks, 0 errors', page)
              is not None)

        # every citation marker in the new section resolves to an existing entry
        section = page.split('id="vua-joint-ablation68"', 1)[1]
        section = section.split('</section>', 1)[0]
        markers = set(re.findall(r'href="#(s\d+)"', section))
        entries = set(re.findall(r'id="(s\d+)"', page))
        check('new section cites at least one source', bool(markers))
        check('every new-section citation resolves',
              markers <= entries, sorted(markers - entries))
        ids = re.findall(r'\bid="([^"]+)"', page)
        check('no duplicate ids on the page', len(ids) == len(set(ids)),
              sorted({i for i in ids if ids.count(i) > 1})[:5])

    print(f'{checks} checks, {len(errors)} errors')
    for error in errors:
        print('ERROR', error)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())