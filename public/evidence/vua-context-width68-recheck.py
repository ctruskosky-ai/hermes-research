#!/usr/bin/env python3
"""Independent stdlib-only recheck of vua-context-width68-results.json.

Separate implementation (no numpy, no sklearn, no lxml, no import of the
runner). Rebuilds every published table cell from the aggregate JSON, recomputes
the derived shares and the pre-registered decision rules, re-derives the
regression-gate constants, and -- when a page path is supplied -- checks the
published HTML section's numbers and structure.

Usage: /usr/bin/python3 vua-context-width68-recheck.py RESULTS.json [PAGE.html]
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


def main():
    data = json.loads(Path(sys.argv[1]).read_text())
    page = Path(sys.argv[2]).read_text() if len(sys.argv) > 2 else None

    arms = ('window2_barrier', 'window2_nobarrier', 'neighbour_bag')
    pooled = data['pooled_out_of_fold']
    targets = pooled['targets']
    positives = pooled['positives']

    # ---- pooled confusions, arithmetic, deltas -----------------------------
    check('pooled target total', targets == 72611, targets)
    check('pooled positives', positives == 11044, positives)
    check('pooled negatives total', all(pooled[a]['tn'] + pooled[a]['fp']
                                        == targets - positives for a in arms))
    for arm in arms:
        v = pooled[arm]
        check(f'{arm} confusion total', v['tp'] + v['fp'] + v['tn'] + v['fn'] == targets)
        check(f'{arm} positives', v['tp'] + v['fn'] == positives)
        check(f'{arm} negatives', v['tn'] + v['fp'] == targets - positives)
        check(f'{arm} precision', close(v['positive_precision'], v['tp'] / (v['tp'] + v['fp'])))
        check(f'{arm} recall', close(v['positive_recall'], v['tp'] / (v['tp'] + v['fn'])))
        check(f'{arm} f1', close(v['positive_f1'], f1(v['tp'], v['fp'], v['fn'])))

    delta_a = pooled['window2_barrier']['positive_f1'] - pooled['window2_nobarrier']['positive_f1']
    delta_b = pooled['window2_barrier']['positive_f1'] - pooled['neighbour_bag']['positive_f1']
    check('delta A', close(pooled['delta_window2_barrier_minus_nobarrier'], delta_a))
    check('delta B', close(pooled['delta_window2_barrier_minus_bag'], delta_b))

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
        for arm in arms:
            v = f[arm]
            check(f'fold {f["fold"]} {arm} total',
                  v['tp'] + v['fp'] + v['tn'] + v['fn'] == f['targets'])
            check(f'fold {f["fold"]} {arm} positives', v['tp'] + v['fn'] == f['positives'])
            check(f'fold {f["fold"]} {arm} f1', close(v['positive_f1'], f1(v['tp'], v['fp'], v['fn'])))
            check(f'fold {f["fold"]} {arm} pooled sum',
                  v['tp'] + v['fp'] + v['tn'] + v['fn'] > 0)
        check(f'fold {f["fold"]} delta A',
              close(f['delta_window2_barrier_minus_nobarrier'],
                    f['window2_barrier']['positive_f1'] - f['window2_nobarrier']['positive_f1']))
        check(f'fold {f["fold"]} delta B',
              close(f['delta_window2_barrier_minus_bag'],
                    f['window2_barrier']['positive_f1'] - f['neighbour_bag']['positive_f1']))
        check(f'fold {f["fold"]} flips A range',
              0 <= f['predictions_disagreeing_nobarrier'] <= f['targets'])
        check(f'fold {f["fold"]} flips B range',
              0 <= f['predictions_disagreeing_bag'] <= f['targets'])
    for arm in arms:
        for cell in ('tp', 'fp', 'tn', 'fn'):
            check(f'pooled {arm} {cell} is fold sum',
                  pooled[arm][cell] == sum(f[arm][cell] for f in folds))

    # ---- bootstrap ---------------------------------------------------------
    boot = data['bootstrap']
    check('bootstrap seed', boot['seed'] == 20261130)
    check('bootstrap draws', boot['draws'] == 2000)
    check('resampler crosschecks', boot['resampler_crosschecks'] == 25 * len(arms))
    for arm in arms:
        low, high = boot['cluster_per_arm'][arm]
        check(f'{arm} cluster interval ordered', low <= high)
        check(f'{arm} cluster interval brackets pooled F1',
              low <= pooled[arm]['positive_f1'] <= high,
              f'{low} {pooled[arm]["positive_f1"]} {high}')
    for key, (low, high) in boot['delta'].items():
        check(f'{key} interval ordered', low <= high)
    iid = boot['iid_per_target_secondary']
    check('iid draws', iid['draws'] == 1000)
    for arm in arms:
        low, high = iid['intervals'][arm]
        check(f'{arm} iid ordered', low <= high)
        check(f'{arm} iid narrower than cluster',
              (high - low) < (boot['cluster_per_arm'][arm][1] - boot['cluster_per_arm'][arm][0]))

    # ---- decision rules ----------------------------------------------------
    decision = data['decision']
    check('verdict domain A', decision['A_window2_barrier']['verdict_domain'].startswith('closed set'))
    for key, arm_pair in (('A_window2_barrier', 'window2_barrier-window2_nobarrier'),
                          ('B_neighbour_bag', 'window2_barrier-neighbour_bag')):
        entry = decision[key]
        low, high = boot['delta'][arm_pair]
        check(f'{key} interval copied', entry['interval'] == [low, high])
        check(f'{key} delta copied', close(entry['pooled_delta'],
                                           delta_a if key.startswith('A') else delta_b))
        excludes = high < 0.0 or low > 0.0
        check(f'{key} excludes-zero flag', entry['interval_excludes_zero'] == excludes)
        expected = 'DISTINGUISHABLE' if excludes else 'NOT_DISTINGUISHABLE'
        check(f'{key} verdict token', entry['verdict'] == expected, entry['verdict'])
        check(f'{key} verdict in closed set',
              entry['verdict'] in ('DISTINGUISHABLE', 'NOT_DISTINGUISHABLE', 'NOT_RUNNABLE'))
        check(f'{key} comparison label', entry['comparison'] == arm_pair.replace('-', ' - '))
        check(f'{key} interval brackets point estimate',
              low <= entry['pooled_delta'] <= high)

    # ---- premise audit -----------------------------------------------------
    p = data['premise_audit']
    check('premise rows', p['targets_total'] == targets)
    check('window2 neighbour keys', p['window2_neighbour_keys_total'] == 4 * targets)
    check('window2 keys per row', p['window2_keys_per_row'] == 5)
    check('bag keys <= 4 per row', p['neighbour_bag_keys_total'] <= 4 * targets)
    check('bag mean', close(p['neighbour_bag_mean_keys_per_row'],
                            p['neighbour_bag_keys_total'] / targets, 1e-6))
    hist = {int(k): v for k, v in p['neighbour_bag_position_bag_size_histogram'].items()}
    check('bag histogram covers all rows', sum(hist.values()) == targets)
    check('bag histogram total keys', sum(k * v for k, v in hist.items()) == p['neighbour_bag_keys_total'])
    check('bag collapses counted', p['rows_with_collapsed_bag_positions']
          == targets - hist.get(4, 0))
    cross = p['crossing_tokens_by_width']
    prior = cross['width1_prior_definition']
    stream1 = cross['width1_stream_definition']
    stream2 = cross['width2_stream_definition']
    check('width1 prior crossing tokens', prior['crossing_tokens'] == 4052)
    check('width1 prior punctuation', prior['punctuation_only'] == 2843)
    check('width1 prior share', close(prior['punctuation_share'],
                                      prior['punctuation_only'] / prior['crossing_tokens'], 1e-6))
    check('width1 prior left+right == tokens',
          prior['left'] + prior['right'] == prior['crossing_tokens'])
    check('width1 prior rows = tokens - both',
          prior['rows_changed'] == prior['crossing_tokens'] - prior['both'])
    check('width1 prior rows', prior['rows_changed'] == 3945)
    check('width1 stream tokens', stream1['crossing_tokens'] >= prior['crossing_tokens'])
    check('width1 stream difference explained',
          stream1['crossing_tokens'] - prior['crossing_tokens']
          == stream1['rows_differing_from_prior_definition'])
    check('width1 stream share', close(stream1['punctuation_share'],
                                       stream1['punctuation_only'] / stream1['crossing_tokens'], 1e-6))
    check('width2 stream share', close(stream2['punctuation_share'],
                                       stream2['punctuation_only'] / stream2['crossing_tokens'], 1e-6))
    check('width2 accounting', stream2['crossing_tokens'] + stream2['surviving_sentinels']
          + stream2['unchanged_positions'] == 4 * targets)
    check('width2 rows changed <= targets', 0 < stream2['rows_changed'] <= targets)
    check('width2 positions changed == tokens', stream2['positions_changed']
          == stream2['crossing_tokens'])
    check('width2 denser than width1', stream2['crossing_tokens'] > prior['crossing_tokens'])
    check('width2 punctuation share below width1',
          stream2['punctuation_share'] < prior['punctuation_share'])
    check('derived 70.2 percent', round(100 * prior['punctuation_share'], 1) == 70.2)
    check('derived 38.5 percent', round(100 * stream2['punctuation_share'], 1) == 38.5)
    punct = p['punctuation_in_the_window2_neighbourhood']
    check('punctuation keys below neighbour total',
          punct['neighbour_keys_punctuation_only'] < p['window2_neighbour_keys_total'])
    check('punctuation rows below targets',
          punct['rows_with_a_punctuation_only_neighbour'] <= targets)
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
    check('gate poslemma f1', close(g['poslemma_f1_on_2026_11_23_split'], 0.41859070464767617))
    check('gate fit split', g['fit_split'] == {'documents': 57, 'fragments': 75,
                                               'targets': 58702, 'positives': 8697})
    check('gate holdout split', g['holdout_split'] == {'documents': 11, 'fragments': 15,
                                                       'targets': 13909, 'positives': 2347})
    bal = g['poslemma_balanced_pooled_confusion']
    check('gate balanced confusion', bal == {'tp': 7996, 'fp': 11279, 'tn': 50288, 'fn': 3048})
    check('gate balanced pooled f1', close(g['poslemma_balanced_pooled_f1'],
                                           f1(bal['tp'], bal['fp'], bal['fn'])))
    w1 = g['window1_68doc_pooled_confusion']
    check('gate window1 68doc confusion', w1 == {'tp': 2489, 'fp': 1699, 'tn': 59868, 'fn': 8555})
    check('gate window1 68doc f1', close(g['window1_68doc_pooled_f1'],
                                         f1(w1['tp'], w1['fp'], w1['fn'])))
    check('gate window1 68doc f1 is 0.3268', close(g['window1_68doc_pooled_f1'],
                                                   0.32681197478991597))
    for i, conf in enumerate(g['window1_68doc_fold_confusions']):
        check(f'gate window1 fold {i} sum',
              conf['tp'] + conf['fp'] + conf['tn'] + conf['fn'] == folds[i]['targets'])
        check(f'gate window1 fold {i} f1',
              close(g['window1_68doc_fold_f1'][i],
                    round(f1(conf['tp'], conf['fp'], conf['fn']), 12), 1e-12))
    check('gate flag window1 68doc', g['window1_68doc_reproduces_t_c3f63b53'] is True)
    check('gate flag balanced', g['poslemma_balanced_reproduces_t_54370dae'] is True)
    check('gate before new fits', g['gate_phase_completed_before_new_arm_fits'] is True)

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
    check('three arms named', set(data['arms']) == set(arms))
    check('fold rule', data['fold_rule'] == 'sort the distinct BNC document codes by ASCII, '
                                           'fold = rank mod 5; groups are whole documents')
    rt = data['runtime']
    check('runtime runs', rt['scored_runs'] == 3)
    check('runtime median', rt['median_seconds'] == sorted(rt['seconds_per_run'])[1])

    # ---- effect diagnostics -----------------------------------------------
    d = data['effect_diagnostics']
    check('flips A pooled >= per-fold max', d['predictions_disagreeing_nobarrier_pooled']
          >= max(f['predictions_disagreeing_nobarrier'] for f in folds))
    check('flips B pooled >= per-fold max',
          d['predictions_disagreeing_bag_pooled']
          >= max(f['predictions_disagreeing_bag'] for f in folds))
    check('flip sign consistency A',
          d['per_fold_delta_signs_nobarrier'] == [
              '+' if f['delta_window2_barrier_minus_nobarrier'] > 0 else
              '-' if f['delta_window2_barrier_minus_nobarrier'] < 0 else '0' for f in folds])
    check('flip sign consistency B',
          d['per_fold_delta_signs_bag'] == [
              '+' if f['delta_window2_barrier_minus_bag'] > 0 else
              '-' if f['delta_window2_barrier_minus_bag'] < 0 else '0' for f in folds])
    check('folds variant ahead A', d['folds_nobarrier_ahead_of_baseline']
          == sum(1 for s in d['per_fold_delta_signs_nobarrier'] if s == '-'))
    check('folds variant ahead B', d['folds_bag_ahead_of_baseline']
          == sum(1 for s in d['per_fold_delta_signs_bag'] if s == '-'))

    # ---- published page ---------------------------------------------------
    if page is not None:
        required = ['vua-context-width68', 'vua-context-width68-title',
                    'vua-context-width68-method', 'vua-context-width68-premise',
                    'vua-context-width68-results', 'vua-context-width68-verdict',
                    'vua-context-width68-limits']
        for ident in required:
            check(f'page id {ident}', f'id="{ident}"' in page)
        check('page forward link', 'href="#vua-context-width68"' in page)
        for value in (f'{pooled["window2_barrier"]["positive_f1"]:.4f}',
                      f'{pooled["window2_nobarrier"]["positive_f1"]:.4f}',
                      f'{pooled["neighbour_bag"]["positive_f1"]:.4f}'):
            check(f'page shows {value}', value in page)
        for entry in ('A_window2_barrier', 'B_neighbour_bag'):
            check(f'page verdict {entry}',
                  decision[entry]['verdict'].replace('_', ' ') in page
                  or decision[entry]['verdict'] in page)
        check('page evidence link', 'evidence/vua-context-width68-results.json' in page)
        check('page descriptive label', 'descriptive, not a pre-registered decision' in page)

    print(f'{checks} checks, {len(errors)} errors')
    for error in errors:
        print('ERROR', error)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())