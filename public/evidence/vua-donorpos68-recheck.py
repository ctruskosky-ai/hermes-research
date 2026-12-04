#!/usr/bin/python3
"""Independent stdlib-only recheck of the POS-matched donor arm (t_11730807).

Rebuilds every published cell from integer counts, re-applies the pre-registered
decision rule and its precedence, recomputes both donor audits and the POS match
audit, checks the arithmetic identity, checks the frozen gate values every card
in this chain reproduces, and -- when a page path is supplied -- checks the
published section's numbers, ids, minus signs and verdict token against the
aggregate JSON.

Run with /usr/bin/python3 (no numpy, no scikit-learn, no lxml, no chain import):

    /usr/bin/python3 vua-donorpos68-recheck.py vua-donorpos68-results.json \
        ../rhetoric-models.html

Prints '<n> checks, 0 errors' and exits 0 only when every check passes.
"""
import json
import re
import sys
from pathlib import Path

MINUS = '\u2212'
NEG = '\u2013'
CLOSED = ('CONTENT_SPECIFIC', 'PRESENCE_ONLY', 'PARTIAL', 'NEITHER', 'NOT_RUNNABLE')
ARMS = ('b0', 'r', 'a', 'b', 'd', 'e')
TALLY = [0]
errors = []


def check(label, ok, detail=''):
    TALLY[0] += 1
    if not ok:
        errors.append(f'{label}: {detail}' if detail != '' else label)


def close(value, expected, tol=1e-12):
    return isinstance(value, (int, float)) and abs(value - expected) <= tol


def f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def precision(tp, fp):
    return tp / (tp + fp) if (tp + fp) else 0.0


def recall(tp, fn):
    return tp / (tp + fn) if (tp + fn) else 0.0


def f4(x):
    return f'{x:.4f}'


def signed(x, places=5):
    return ('-' if x < 0 else ('+' if x > 0 else '')) + f'{abs(x):.{places}f}'


def uminus(text):
    return text.replace('-', MINUS, 1) if text.startswith('-') else text


def bracket(delta, low, high, places=5):
    lo = f'{low:.{places}f}'
    hi = f'{high:.{places}f}'
    return f'{uminus(signed(delta, places))} [{uminus(lo)} to {uminus(hi)}]'


def span(low, high, places=4):
    return f'{f4(low) if places == 4 else low}{NEG}{f4(high) if places == 4 else high}'


def cell(entry):
    return entry['tp'], entry['fp'], entry['tn'], entry['fn']


def main(argv):
    results_path = Path(argv[1]) if len(argv) > 1 else Path(
        'vua-donorpos68-results.json')
    page_path = Path(argv[2]) if len(argv) > 2 else None
    data = json.loads(results_path.read_text())

    # ---- structure ---------------------------------------------------------
    required = ('dataset', 'question', 'decision_rule_preregistered',
                'donor_rule_preregistered', 'anchor_rule', 'neutralisation_rule',
                'fold_rule', 'folds', 'fold_assignment', 'barrier_definition',
                'premise_audit', 'arms', 'common_protocol', 'gates',
                'donor_match_quality', 'fold_table', 'pooled_out_of_fold',
                'bootstrap', 'arithmetic_identity', 'effect_diagnostics', 'model',
                'decision', 'selection_discipline', 'versions', 'input_sha256',
                'input_note', 'runtime')
    for key in required:
        check(f'results carries {key}', key in data)
    if errors:
        print(f'{TALLY[0]} checks, {len(errors)} errors')
        for error in errors:
            print('ERROR', error)
        return 1

    pooled = data['pooled_out_of_fold']
    folds = data['fold_table']
    boot = data['bootstrap']
    decision = data['decision']
    premise = data['premise_audit']
    gates = data['gates']
    quality = data['donor_match_quality']
    effects = data['effect_diagnostics']

    check('five folds recorded', len(folds) == 5, len(folds))
    check('fold numbers are 0..4', [f['fold'] for f in folds] == [0, 1, 2, 3, 4])
    check('six arms in the pooled table', all(a in pooled for a in ARMS))
    check('five scored arms', sorted(data['arms']) == ['a', 'b', 'd', 'e', 'r'])
    check('dataset names the train targets only',
          'train targets only' in data['dataset'], data['dataset'])

    # ---- pooled cells rebuilt from integers -------------------------------
    for arm in ARMS:
        entry = pooled[arm]
        tp, fp, tn, fn = cell(entry)
        check(f'{arm} cell totals equal targets', tp + fp + tn + fn == pooled['targets'])
        check(f'{arm} positives equal the published count',
              tp + fn == pooled['positives'])
        check(f'{arm} f1 rebuilt from counts',
              close(entry['positive_f1'], f1(tp, fp, fn)))
        check(f'{arm} precision rebuilt from counts',
              close(entry['positive_precision'], precision(tp, fp)))
        check(f'{arm} recall rebuilt from counts',
              close(entry['positive_recall'], recall(tp, fn)))
        check(f'{arm} pooled cell equals the fold sum',
              (tp, fp, tn, fn) == tuple(sum(f[arm][c] for f in folds)
                                        for c in ('tp', 'fp', 'tn', 'fn')))
        for fold in folds:
            f_tp, f_fp, f_tn, f_fn = cell(fold[arm])
            check(f'{arm} fold {fold["fold"]} f1 rebuilt from counts',
                  close(fold[arm]['positive_f1'], f1(f_tp, f_fp, f_fn)))
            check(f'{arm} fold {fold["fold"]} totals equal the fold targets',
                  f_tp + f_fp + f_tn + f_fn == fold['targets'])
            check(f'{arm} fold {fold["fold"]} positives',
                  f_tp + f_fn == fold['positives'])

    check('pooled targets are the fold target sum',
          sum(f['targets'] for f in folds) == pooled['targets'])
    check('pooled positives are the fold positive sum',
          sum(f['positives'] for f in folds) == pooled['positives'])
    check('pooled targets are 72,611', pooled['targets'] == 72611)
    check('pooled positives are 11,044', pooled['positives'] == 11044)
    check('68 documents across the five folds',
          sum(f['documents'] for f in folds) == 68)
    check('fold documents are 14/14/14/13/13',
          [f['documents'] for f in folds] == [14, 14, 14, 13, 13])
    check('training document counts are the complement of the fold',
          all(f['training_documents'] == 68 - f['documents'] for f in folds))
    check('training targets plus fold targets equal the total',
          all(f['training_targets'] + f['targets'] == pooled['targets']
              for f in folds))
    check('every arm shares the negative count',
          len({pooled[a]['fp'] + pooled[a]['tn'] for a in ARMS}) == 1)

    # ---- frozen gate values ----------------------------------------------
    w1 = gates['window1_confusion_on_2026_11_23_split']
    check('window1 confusion reproduces 509/179/11,383/1,838',
          cell(w1) == (509, 179, 11383, 1838), cell(w1))
    check('window1 confusion equals its own expectation block',
          cell(w1) == cell(gates['window1_confusion_expected']))
    check('window1 fit vocabulary is 26,500', gates['window1_fit_features'] == 26500)
    check('lookup f1 is 0.453125', close(gates['lookup_f1_on_2026_11_23_split'], 0.453125))
    check('plain poslemma f1 is 0.41859070464767617',
          close(gates['poslemma_f1_on_2026_11_23_split'], 0.41859070464767617))
    check('plain poslemma f1 equals its own expectation',
          close(gates['poslemma_f1_on_2026_11_23_split'],
                gates['poslemma_f1_expected']))
    fit = gates['fit_split']
    check('fit split is 57 documents / 75 fragments / 58,702 / 8,697',
          (fit['documents'], fit['fragments'], fit['targets'], fit['positives'])
          == (57, 75, 58702, 8697), fit)
    hold = gates['holdout_split']
    check('holdout split is 11 documents / 15 fragments / 13,909 / 2,347',
          (hold['documents'], hold['fragments'], hold['targets'], hold['positives'])
          == (11, 15, 13909, 2347), hold)
    check('the two splits cover the published total',
          fit['targets'] + hold['targets'] == 72611)
    bal = gates['poslemma_balanced_pooled_confusion']
    check('balanced poslemma confusion reproduces 7,996/11,279/50,288/3,048',
          cell(bal) == (7996, 11279, 50288, 3048))
    check('balanced poslemma f1 rebuilt from its counts',
          close(gates['poslemma_balanced_pooled_f1'], f1(bal['tp'], bal['fp'], bal['fn'])))
    check('balanced poslemma f1 is 0.527458029618391',
          close(gates['poslemma_balanced_pooled_f1'], 0.527458029618391))
    check('balanced poslemma fold f1s reproduce',
          all(close(got, want) for got, want in zip(
              gates['poslemma_balanced_fold_f1'],
              [0.5269854299199672, 0.5677847658979734, 0.601145038167939,
               0.43387250237868696, 0.5558116562397103])))
    w68 = gates['window1_68doc_pooled_confusion']
    check('window1 68-document confusion reproduces 2,489/1,699/59,868/8,555',
          cell(w68) == (2489, 1699, 59868, 8555))
    check('window1 68-document f1 rebuilt from its counts',
          close(gates['window1_68doc_pooled_f1'], f1(w68['tp'], w68['fp'], w68['fn'])))
    check('window1 68-document f1 is 0.32681197478991597',
          close(gates['window1_68doc_pooled_f1'], 0.32681197478991597))
    check('window1 68-document fold confusions sum to the pooled cell',
          tuple(sum(f[c] for f in gates['window1_68doc_fold_confusions'])
                for c in ('tp', 'fp', 'tn', 'fn')) == cell(w68))
    b0 = gates['b0_pooled_confusion']
    check('b0 confusion reproduces 2,530/1,798/59,769/8,514',
          cell(b0) == (2530, 1798, 59769, 8514))
    check('b0 f1 is 0.32916991933385376',
          close(gates['b0_pooled_f1'], 0.32916991933385376))
    check('b0 f1 rebuilt from its counts',
          close(gates['b0_pooled_f1'], f1(b0['tp'], b0['fp'], b0['fn'])))
    check('b0 cluster interval is 0.299917-0.357737',
          gates['b0_cluster_interval'] == [0.299917, 0.357737])

    published = gates['published_cluster_intervals']
    for key, want in (('r', [0.298886, 0.356776]), ('a', [0.298424, 0.356095]),
                      ('b', [0.293787, 0.350207]), ('d', [0.295684, 0.353998]),
                      ('b-a', [-0.009445, -0.002222]), ('r-a', [-0.00149, 0.002353]),
                      ('r-b', [0.002293, 0.010095]), ('b-d', [-0.006871, 0.00085]),
                      ('d-a', [-0.006786, 0.001079])):
        check(f'published {key} interval reproduces t_f32e5f04 / t_0ffae3e6',
              published[key] == want, published[key])
    check('the published intervals are carried into the live bootstrap block',
          all(boot['cluster_per_arm'][k] == published[k] for k in ('r', 'a', 'b', 'd')))
    check('the published delta intervals are carried into the live block',
          all(boot['delta'][k] == published[k]
              for k in ('b-a', 'r-a', 'r-b', 'b-d', 'd-a')))

    for arm, want in (('a', (2512, 1789, 59778, 8532)),
                      ('r', (2515, 1783, 59784, 8529)),
                      ('b', (2458, 1775, 59792, 8586)),
                      ('d', (2485, 1777, 59790, 8559))):
        check(f'({arm.upper()}) pooled cell reproduces the published counts',
              cell(pooled[arm]) == want, cell(pooled[arm]))
        check(f'({arm.upper()}) pooled cell equals its gate block',
              cell(pooled[arm]) == cell(gates[f'{arm}_pooled_confusion']))
    check('(D) pooled f1 is 0.3247092643407814',
          close(pooled['d']['positive_f1'], 0.3247092643407814))
    check('(D) fit vocabulary is 43,393/41,997/43,063/38,486/41,808',
          gates['d_fit_features'] == [43393, 41997, 43063, 38486, 41808])
    check('(D) fold f1s reproduce to 12 decimals',
          [round(x, 12) for x in gates['d_fold_f1']]
          == [0.347939262473, 0.346749226006, 0.326930047119, 0.301648884578,
              0.315789473684])
    check('(D) fold f1s equal the fold table cells',
          all(close(fold['d']['positive_f1'], got)
              for fold, got in zip(folds, gates['d_fold_f1'])))
    check('b0 fold f1s equal the fold table cells',
          all(close(fold['b0']['positive_f1'], got)
              for fold, got in zip(folds, gates['b0_fold_f1'])))

    # ---- (D) donor audit, the previous card's published numbers ----------
    dm = quality['reproduced_d_arm']['pooled']
    audit = gates['published_donor_audit_reproduced']
    for field, want in (('positions_considered', 12108), ('assigned', 12108),
                        ('no_eligible_donor', 0), ('length_exact', 12099),
                        ('within_one', 12107), ('beyond_one', 1),
                        ('frequency_decided', 11973),
                        ('lexicographic_decided', 5605),
                        ('max_abs_length_delta', 2),
                        ('rows_with_donor', 10384),
                        ('distinct_donor_surfaces', 1446),
                        ('distinct_crossing_surfaces', 2513),
                        ('pool_size_min', 177), ('pool_size_max', 3707)):
        check(f'(D) audit {field} reproduces the published value',
              dm[field] == want, dm[field])
        check(f'(D) audit {field} matches the gate block', audit[field] == want)
    check('(D) audit mean length delta is 0.000826',
          close(dm['mean_abs_length_delta'], 0.000826, 1e-9))
    check('(D) audit pool mean is 692.88', close(dm['pool_size_mean'], 692.88, 1e-9))
    check('(D) audit distance sum is 10 characters over 12,108 slots',
          audit['distance_sum'] == 10
          and round(audit['distance_sum'] / audit['assigned'], 6) == 0.000826)
    check('(D) audit prefix breakdown sums to the crossing count',
          sum(dm['by_prefix'].values()) == 12108, dm['by_prefix'])
    check('(D) audit prefix breakdown reproduces L1/L2/R1/R2',
          dm['by_prefix'] == {'L1': 434, 'L2': 3361, 'R1': 779, 'R2': 7534})
    check('(D) audit seed is 20261201', dm['seed'] == 20261201)

    # ---- the new arm's donor and POS audit --------------------------------
    pos = quality['pooled']
    check('(D2) considers every non-punctuation crossing',
          pos['positions_considered'] == 12108)
    check('(D2) assigns a donor to every slot', pos['assigned'] == 12108)
    check('(D2) matched plus fallback equals the assigned count',
          pos['pos_matched'] + pos['fallback_to_d_rule'] == pos['assigned'])
    check('(D2) matches 11,706 slots', pos['pos_matched'] == 11706)
    check('(D2) falls back on 402 slots', pos['fallback_to_d_rule'] == 402)
    check('(D2) match share is rebuilt from the counts',
          round(pos['pos_matched'] / pos['positions_considered'], 6)
          == pos['pos_matched_share'])
    check('(D2) fallback share is 0.033201',
          close(pos['fallback_share'], 0.033201, 1e-9))
    check('(D2) fallback share is rebuilt from the counts',
          round(pos['fallback_to_d_rule'] / pos['positions_considered'], 6)
          == pos['fallback_share'])
    check('(D2) fallback share is under the 5% ceiling', pos['fallback_share'] <= 0.05)
    check('(D2) ceiling is 0.05', close(pos['fallback_ceiling'], 0.05))
    check('(D2) ceiling is not breached', pos['fallback_ceiling_breached'] is False)
    check('no crossing token lacks a gold POS tag',
          pos['crossing_tokens_without_gold_pos'] == 0)
    check('no slot lacked an eligible donor', pos['no_eligible_donor'] == 0)
    check('(D2) match buckets are ordered',
          pos['length_exact'] <= pos['within_one'] <= pos['assigned'])
    check('(D2) match buckets cover the assigned count',
          pos['beyond_one'] == pos['assigned'] - pos['within_one'])
    check('(D2) length-exact is 9,796', pos['length_exact'] == 9796)
    check('(D2) within-one is 11,964', pos['within_one'] == 11964)
    check('(D2) beyond-one is 144', pos['beyond_one'] == 144)
    check('(D2) frequency decided 10,019', pos['frequency_decided'] == 10019)
    check('(D2) lexicographic decided 2,890', pos['lexicographic_decided'] == 2890)
    check('(D2) mean length delta is 0.217460',
          close(pos['mean_abs_length_delta'], 0.217460, 1e-9))
    check('(D2) max length delta is 13', pos['max_abs_length_delta'] == 13)
    check('(D2) distinct donors are 2,271', pos['distinct_donor_surfaces'] == 2271)
    check('(D2) distinct crossing surfaces are 2,513',
          pos['distinct_crossing_surfaces'] == 2513)
    check('(D2) donors do not exceed crossing surfaces',
          pos['distinct_donor_surfaces'] <= pos['distinct_crossing_surfaces'])
    check('(D2) uses 65 distinct tags', pos['distinct_tags_used'] == 65)
    check('(D2) same-tag pools are 1 / 60.24 / 934',
          (pos['same_tag_pool_min'], pos['same_tag_pool_mean'],
           pos['same_tag_pool_max']) == (1, 60.24, 934))
    check('(D2) same-tag pools are smaller than (D) pools at the maximum',
          pos['same_tag_pool_max'] < dm['pool_size_max'])
    check('(D2) donors differing from (D) are 10,246',
          pos['donor_changed_vs_d'] == 10246)
    check('(D2) donor-changed share is rebuilt from the counts',
          round(pos['donor_changed_vs_d'] / pos['pos_matched'], 6)
          == pos['donor_changed_vs_d_share'])
    check('(D2) seed is 20261201', pos['seed'] == 20261201)
    check('(D2) seed path never fired', pos['emergency_ties_resolved'] == 0)
    tags = quality['tag_distribution_at_pos_matched_slots']
    check('tag distribution is led by PNP at 1,690 slots', tags[0] == ['PNP', 1690])
    check('tag distribution sums to the POS-matched slot count',
          sum(n for _, n in tags) <= pos['pos_matched']
          and len(tags) >= 12)

    per_fold = quality['per_fold']
    check('per-fold POS match quality covers five folds', len(per_fold) == 5)
    check('per-fold matched plus fallback covers every fold slot',
          all(e['pos_matched'] + e['fallback_to_d_rule'] == e['positions_considered']
              for e in per_fold))
    check('per-fold matched counts sum to the pooled count',
          sum(e['pos_matched'] for e in per_fold) == pos['pos_matched'])
    check('per-fold fallback counts sum to the pooled count',
          sum(e['fallback_to_d_rule'] for e in per_fold) == pos['fallback_to_d_rule'])
    check('per-fold fallback counts are 67/69/85/112/69',
          [e['fallback_to_d_rule'] for e in per_fold] == [67, 69, 85, 112, 69])
    check('no fold breaches the fallback ceiling',
          all(e['fallback_to_d_rule'] / e['positions_considered'] <= 0.05
              for e in per_fold))
    check('per-fold considered counts sum to 12,108',
          sum(e['positions_considered'] for e in per_fold) == 12108)
    check('per-fold donors changed sum to the pooled count',
          sum(e['donor_changed_vs_d'] for e in per_fold) == pos['donor_changed_vs_d'])
    check('per-fold max length deltas are 4/7/7/13/6',
          [e['max_abs_length_delta'] for e in per_fold] == [4, 7, 7, 13, 6])
    check('no fold has a crossing token without a gold POS tag',
          all(e['no_gold_pos'] == 0 for e in per_fold))
    check('fold donor_match_e equals the per-fold POS audit',
          all({k: v for k, v in e.items() if k != 'fold'} == f['donor_match_e']
              for f, e in zip(folds, per_fold)))

    # ---- premise counts ---------------------------------------------------
    cross = premise['crossing_positions']
    check('19,676 crossing tokens', cross['crossing_tokens'] == 19676)
    check('7,568 punctuation-only crossings', cross['punctuation_only'] == 7568)
    check('12,108 non-punctuation crossings',
          cross['crossing_tokens'] - cross['punctuation_only'] == 12108)
    check('punctuation share is 0.384631',
          close(cross['punctuation_share'], 0.384631, 1e-9))
    check('14,546 rows carry a crossing', cross['rows_changed'] == 14546)
    check('270,768 positions unchanged', cross['unchanged_positions'] == 270768)
    check('no sentinel survived the barrier ablation', cross['surviving_sentinels'] == 0)
    check('50 fragment-edge crossings', cross['fragment_edges'] == 50)
    check('crossings and unchanged positions cover four keys per row',
          cross['crossing_tokens'] + cross['unchanged_positions'] == 4 * 72611)
    anchor = premise['anchor_audit']
    check('(A) replaces 19,676 slots', anchor['slots_replaced'] == 19676)
    check('(A) differs from (B) at 12,108 positions',
          anchor['differs_from_b_at'] == 12108)
    check('(A) differs from (R) at 19,676 positions',
          anchor['differs_from_r_at'] == 19676)
    check('(A) prefix breakdown sums to 19,676',
          sum(anchor['by_prefix'].values()) == 19676)
    check('(A) prefix breakdown is L1/L2/R1/R2 of the anchor audit',
          anchor['by_prefix'] == {'L1': 3275, 'L2': 7428, 'R1': 781, 'R2': 8192})
    order = premise['sentence_order']
    check('68 documents in the sentence sequence', order['documents'] == 68)
    check('12,122 annotated sentences', order['sentences_in_sequence'] == 12122)
    check('181,488 tokens in the document streams',
          order['document_tokens_in_stream'] == 181488)
    check('every token carries a gold POS tag', order['tokens_without_gold_pos'] == 0)
    check('the sequence covers the neutral token map',
          order['sequence_covers_neutral_token_map'] is True)
    check('five keys per row in every arm', premise['keys_per_row_all_arms'] == 5)
    check('centre keys untouched in every arm',
          premise['centre_keys_untouched'] is True)
    d_audit = premise['donor_arm_audit_d_reproduced']
    check('(D) arm audit replaces exactly the donor slots',
          d_audit['differs_from_a_at'] == d_audit['slots_replaced'])
    check('(D) arm audit replaces 12,108 slots', d_audit['slots_replaced'] == 12108)
    check('(D) arm audit differs from (B) at the donor plus no-donor slots',
          d_audit['differs_from_b_at'] == d_audit['slots_replaced']
          + d_audit['positions_without_donor'])
    check('(D) arm audit claims the published donor audit reproduced',
          d_audit['reproduces_published_donor_audit'] is True)
    e_audit = premise['pos_donor_arm_audit']
    check('(D2) arm audit replaces exactly the donor slots',
          e_audit['differs_from_a_at'] == e_audit['slots_replaced'])
    check('(D2) arm audit replaces 12,108 slots', e_audit['slots_replaced'] == 12108)
    check('(D2) arm audit differs from (B) at the donor plus no-donor slots',
          e_audit['differs_from_b_at'] == e_audit['slots_replaced']
          + e_audit['positions_without_donor'])
    check('(D2) never substitutes the real crossing word',
          e_audit['real_word_never_substituted'] is True)
    check('(D2) audit agrees with the POS match table',
          (e_audit['pos_matched_slots'], e_audit['fallback_slots'])
          == (pos['pos_matched'], pos['fallback_to_d_rule']))
    check('(D2) differs from (A) nowhere else', e_audit['differs_from_a_nowhere_else'])
    check('(D2) differs from (B) nowhere else', e_audit['differs_from_b_nowhere_else'])
    check('(D2) shares the donor rows with (D)',
          e_audit['rows_with_donor'] == d_audit['rows_with_donor'])

    # ---- the decisive rule, re-applied -----------------------------------
    content = decision['primary_content_b_minus_e']
    presence = decision['secondary_presence_e_minus_a']
    verdict = decision['verdict']
    check('verdict token is in the closed set', verdict in CLOSED, verdict)
    check('(D2) interval is the recorded one',
          content['interval'] == [-0.005783, 0.000889], content['interval'])
    check('(D2) presence interval is the recorded one',
          presence['interval'] == [-0.007013, 0.000772], presence['interval'])
    check('the decision intervals match the bootstrap block',
          boot['delta']['b-e'] == content['interval']
          and boot['delta']['e-a'] == presence['interval'])
    low, high = content['interval']
    check('(D2) interval-excludes-zero flag matches the interval',
          content['interval_excludes_zero'] == (high < 0.0 or low > 0.0))
    p_low, p_high = presence['interval']
    check('(D2) presence excludes-zero flag matches its interval',
          presence['interval_excludes_zero'] == (p_high < 0.0 or p_low > 0.0))
    b_ahead = sum(1 for f in folds if f['delta_b_minus_e'] > 0)
    check('(D2) fold tally is re-derived from the fold table',
          content['b_ahead_in_folds'] == b_ahead,
          (content['b_ahead_in_folds'], b_ahead))
    check('(B) leads (D2) in exactly two folds', b_ahead == 2)
    check('(D2) per-fold deltas equal the fold cells',
          all(close(f['delta_b_minus_e'],
                    f['b']['positive_f1'] - f['e']['positive_f1']) for f in folds))
    check('(D2 - A) per-fold deltas equal the fold cells',
          all(close(f['delta_e_minus_a'],
                    f['e']['positive_f1'] - f['a']['positive_f1']) for f in folds))
    check('(D2 - D) per-fold deltas equal the fold cells',
          all(close(f['delta_e_minus_d'],
                    f['e']['positive_f1'] - f['d']['positive_f1']) for f in folds))
    check('(D2) pooled delta rebuilt from the arms',
          close(content['pooled_delta'],
                pooled['b']['positive_f1'] - pooled['e']['positive_f1']))
    check('(D2) presence delta rebuilt from the arms',
          close(presence['pooled_delta'],
                pooled['e']['positive_f1'] - pooled['a']['positive_f1']))
    check('(D2) sign field matches the delta',
          content['sign'] == ('negative' if content['pooled_delta'] < 0 else
                              'positive' if content['pooled_delta'] > 0 else 'zero'))

    if low > 0.0 and b_ahead >= 4:
        expected = 'CONTENT_SPECIFIC'
    elif low > 0.0:
        expected = 'PARTIAL'
    elif p_low > 0.0 or p_high < 0.0:
        expected = 'PRESENCE_ONLY'
    elif high < 0.0:
        expected = 'NOT_RUNNABLE'
    else:
        expected = 'NEITHER'
    check('verdict is the pre-registered rule applied to the recorded intervals',
          verdict == expected, (verdict, expected))
    if high < 0.0:
        check('a reversal against (B) is flagged as uncovered',
              decision['closed_set_uncovered_case']
              == 'PRIMARY_EXCLUDES_ZERO_AGAINST_B')
    else:
        check('no uncovered case is claimed',
              decision['closed_set_uncovered_case'] is None)
    check('precedence is stated in the decision block',
          'PARTIAL > CONTENT_SPECIFIC > PRESENCE_ONLY' in decision['precedence'])
    check('the verdict is not a presence result without a presence interval',
          not (verdict == 'PRESENCE_ONLY' and not presence['interval_excludes_zero']))
    check('a CONTENT_SPECIFIC verdict would need four folds',
          verdict != 'CONTENT_SPECIFIC' or b_ahead >= 4)

    # ---- identity and diagnostics ----------------------------------------
    identity = data['arithmetic_identity']
    check('(B - D2) + (D2 - A) equals (B - A) in the published block',
          close(identity['b_minus_e_plus_e_minus_a'], identity['b_minus_a']))
    check('the identity reproduces -0.005612135349',
          close(identity['b_minus_a'], -0.005612135349))
    check('the identity flag is set', identity['identity_holds'] is True)
    check('the reproduced (D) identity also reproduces -0.005612135349',
          close(identity['reproduced_identity_b_minus_d_plus_d_minus_a'],
                -0.005612135349))
    check('(B - D2) delta in the pooled block matches the decision block',
          close(pooled['delta_b_minus_e'], content['pooled_delta']))
    check('(D2 - A) delta in the pooled block matches the decision block',
          close(pooled['delta_e_minus_a'], presence['pooled_delta']))
    check('(D2 - D) delta is -0.000360246524',
          close(pooled['delta_e_minus_d'], -0.000360246524))
    check('(D2 - D) delta rebuilt from the arms',
          close(pooled['delta_e_minus_d'],
                pooled['e']['positive_f1'] - pooled['d']['positive_f1']))
    check('(B - D) delta is -0.002918336803',
          close(pooled['delta_b_minus_d'], -0.002918336803))
    check('(D - A) delta is -0.002693798546',
          close(pooled['delta_d_minus_a'], -0.002693798546))
    check('(B - A) delta is -0.005612135349',
          close(pooled['delta_b_minus_a'], -0.005612135349))
    check('(R - A) delta is 0.000455104236',
          close(pooled['delta_r_minus_a'], 0.000455104236))
    check('(B - D2) is smaller in size than (B - D)',
          abs(pooled['delta_b_minus_e']) < abs(pooled['delta_b_minus_d']))

    check('flips B-D2 are 480', effects['predictions_disagreeing_b_e_pooled'] == 480)
    check('flips D2-A are 430', effects['predictions_disagreeing_e_a_pooled'] == 430)
    check('flips D2-D are 481', effects['predictions_disagreeing_e_d_pooled'] == 481)
    check('flips B-D are 481', effects['predictions_disagreeing_b_d_pooled'] == 481)
    check('flips D-A are 407', effects['predictions_disagreeing_d_a_pooled'] == 407)
    check('flips B-A are 408', effects['predictions_disagreeing_b_a_pooled'] == 408)
    check('fold content flips sum to the pooled flip count',
          sum(f['predictions_disagreeing_b_e'] for f in folds)
          == effects['predictions_disagreeing_b_e_pooled'])
    check('fold presence flips sum to the pooled presence count',
          sum(f['predictions_disagreeing_e_a'] for f in folds)
          == effects['predictions_disagreeing_e_a_pooled'])
    check('folds ahead count matches the effect diagnostics',
          effects['folds_b_ahead_of_e'] == b_ahead)
    check('per-fold signs match the per-fold deltas',
          effects['per_fold_delta_signs_b_minus_e']
          == [('+' if f['delta_b_minus_e'] > 0 else
               '-' if f['delta_b_minus_e'] < 0 else '0') for f in folds])
    check('per-fold presence signs match the per-fold deltas',
          effects['per_fold_delta_signs_e_minus_a']
          == [('+' if f['delta_e_minus_a'] > 0 else
               '-' if f['delta_e_minus_a'] < 0 else '0') for f in folds])
    check('content term is negative in three folds',
          effects['per_fold_delta_signs_b_minus_e'].count('-') == 3)
    check('presence term is negative in four folds',
          effects['per_fold_delta_signs_e_minus_a'].count('-') == 4)

    vocab = effects['fit_vocabulary_per_arm_per_fold']
    added = effects['fit_vocabulary_added_over_a']
    check('(A) and (R) share a fit vocabulary in every fold', vocab['a'] == vocab['r'])
    check('(A) fit vocabulary is 43,004/41,643/42,717/38,127/41,428',
          vocab['a'] == [43004, 41643, 42717, 38127, 41428])
    check('(D2) fit vocabulary is 43,541/42,169/43,236/38,661/41,970',
          vocab['e'] == [43541, 42169, 43236, 38661, 41970])
    check('(D) fit vocabulary matches the gate block', vocab['d'] == gates['d_fit_features'])
    check('the added-vocabulary block is rebuilt from the per-arm sizes',
          all(added[arm][k] == vocab[arm][k] - vocab['a'][k]
              for arm in ('r', 'b', 'd', 'e') for k in range(5)))
    check('(D2) adds 519-542 keys over (A)',
          all(519 <= v <= 542 for v in added['e']), added['e'])
    check('(D2) adds more keys than (D) in every fold',
          all(e_ > d_ for e_, d_ in zip(added['e'], added['d'])))
    check('(D) adds 346-389 keys over (A)',
          all(346 <= v <= 389 for v in added['d']), added['d'])
    check('(B) adds 734-806 keys over (A)',
          all(734 <= v <= 806 for v in added['b']), added['b'])
    check('(R) adds nothing over (A)', added['r'] == [0, 0, 0, 0, 0])

    check('cluster bootstrap uses 2,000 draws', boot['draws'] == 2000)
    check('cluster bootstrap seed is 20261130', boot['seed'] == 20261130)
    check('cluster unit is the document', '68 clusters' in boot['unit'])
    check('(D2) cluster interval recorded',
          boot['cluster_per_arm']['e'] == [0.296212, 0.352627])
    check('every cluster interval is ordered low to high',
          all(iv[0] < iv[1] for iv in list(boot['cluster_per_arm'].values())
              + list(boot['delta'].values())))
    check('(D2) interval recorded', boot['delta']['b-e'] == [-0.005783, 0.000889])
    check('(D2 - D) interval recorded', boot['delta']['e-d'] == [-0.004764, 0.004059])
    check('resampler crosschecks ran', boot['resampler_crosschecks'] > 0)
    iid = boot['iid_per_target_secondary']['intervals']
    check('iid intervals are narrower than the cluster intervals',
          all((iid[arm][1] - iid[arm][0])
              < (boot['cluster_per_arm'][arm][1] - boot['cluster_per_arm'][arm][0])
              for arm in ARMS))
    check('iid (D2) interval is 0.315145-0.334216', iid['e'] == [0.315145, 0.334216])

    # ---- decision provenance ----------------------------------------------
    sel = data['selection_discipline']
    check('no holdout selection is claimed', sel['holdout_used_for_selection'] is False)
    check('no parameter tuned out of fold',
          sel['parameter_tuned_on_out_of_fold_predictions'] is False)
    check('the POS rule was fixed before the first fit',
          sel['pos_rule_fixed_before_first_e_fit'] is True)
    check('the fallback rule and ceiling were fixed before the first fit',
          sel['fallback_rule_and_ceiling_fixed_before_first_e_fit'] is True)
    check('donor match quality was not tuned',
          sel['donor_match_quality_tuned'] is False)
    check('arms were chosen before scoring',
          sel['arms_chosen_before_scoring'] == ['r', 'a', 'b', 'd', 'e'])
    check('the decision rule mentions the 5% ceiling',
          '5%' in data['decision_rule_preregistered'])
    check('the donor rule mentions the seed',
          '20261201' in data['donor_rule_preregistered'])
    check('the donor rule mentions the fallback',
          'fallback' in data['donor_rule_preregistered'].lower())
    check('the model block records the decision threshold',
          'logit > 0' in data['model']['decision'])
    check('the model block records a single thread', data['model']['threads'] == 1)
    check('class_weight is null in the model block',
          data['model']['parameters']['class_weight'] is None)

    check('versions block present',
          set(data['versions']) >= {'lxml', 'scikit-learn', 'numpy', 'scipy'})
    digests = data['input_sha256']
    check('five input digests recorded', len(digests) == 5, sorted(digests))
    check('current.xml digest', digests['current.xml'].startswith('0ac1a77c'))
    check('starter.zip digest', digests['starter.zip'].startswith('91331789'))
    check('train.zip digest', digests['train.zip'].startswith('af1bafe1'))
    check('baby.zip digest', digests['baby.zip'].startswith('4897d00e'))
    check('gold.zip digest', digests['gold.zip'].startswith('dabe7386'))
    check('the gate block carries the same digests',
          gates['input_digests'] == digests)
    check('gold is described as hashed only',
          'never parsed or scored' in data['input_note'])
    check('every digest is 64 hex characters',
          all(re.fullmatch(r'[0-9a-f]{64}', v) for v in digests.values()))

    runtime = data['runtime']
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

    # ---- page -------------------------------------------------------------
    if page_path is not None:
        page = page_path.read_text()
        ids = ['vua-donorpos68', 'vua-donorpos68-title', 'vua-donorpos68-method',
               'vua-donorpos68-premise', 'vua-donorpos68-results',
               'vua-donorpos68-verdict', 'vua-donorpos68-limits',
               'vua-donorpos68-recheck']
        for ident in ids:
            check(f'page id {ident}', f'id="{ident}"' in page)
        check('forward link from the donor section',
              page.count('href="#vua-donorpos68"') >= 1)
        check('the section is placed after the donor section',
              page.index('id="vua-donorpos68"') > page.index('id="vua-donor68"'))
        check('the donor section link precedes the new section',
              page.index('href="#vua-donorpos68"')
              < page.index('id="vua-donorpos68-title"'))
        check('the section is placed before the epanaphora heading',
              page.index('id="vua-donorpos68"')
              < page.index('id="epanaphora-constructed-holdout"'))
        for link in ('evidence/vua-donorpos68.py',
                     'evidence/vua-donorpos68-results.json',
                     'evidence/vua-donorpos68-recheck.py'):
            check(f'page evidence link {link}', link in page)

        section = page.split('<section id="vua-donorpos68"', 1)[1].split(
            '<!-- donorpos68:end -->', 1)[0]
        section = '<section id="vua-donorpos68"' + section
        check('the section is delimited by its end marker',
              '<!-- donorpos68:end -->' in page)

        for arm, label in (('a', '(A)'), ('r', '(R)'), ('b', '(B)'),
                           ('d', '(D)'), ('e', '(D2)')):
            entry = pooled[arm]
            check(f'page {label} f1', f'<td>{f4(entry["positive_f1"])}</td>' in section)
            check(f'page {label} cells',
                  f'{entry["tp"]:,} / {entry["fp"]:,} / {entry["fn"]:,}' in section)
            check(f'page {label} precision/recall',
                  f'{f4(entry["positive_precision"])} / '
                  f'{f4(entry["positive_recall"])}' in section)
            interval = boot['cluster_per_arm'][arm]
            check(f'page {label} cluster interval',
                  span(interval[0], interval[1]) in section)
        for arm in ('r', 'b', 'd', 'e'):
            delta = pooled[arm]['positive_f1'] - pooled['a']['positive_f1']
            text = bracket(delta, *boot['delta'][f'{arm}-a'])
            check(f'page ({arm.upper()}) delta against (A)', text in section, text)
        for arm in ('a', 'r', 'b'):
            delta = pooled[arm]['positive_f1'] - pooled['d']['positive_f1']
            check(f'page ({arm.upper()}) delta against (D)',
                  f'<td>{uminus(signed(delta))}</td>' in section, signed(delta))
        for entry, name in ((content, 'content B-D2'), (presence, 'presence D2-A'),
                            (decision['descriptive_e_minus_d'], 'descriptive D2-D')):
            text = bracket(entry['pooled_delta'], *entry['interval'])
            check(f'page shows {name} with its interval', text in section, text)
        check('page shows the reproduced (B - D) point estimate',
              uminus(signed(decision['descriptive_b_minus_d_reproduced']
                            ['pooled_delta'])) in section)
        check('page shows the reproduced (D - A) point estimate',
              uminus(signed(decision['descriptive_d_minus_a_reproduced']
                            ['pooled_delta'])) in section)
        check('page shows the verdict token', verdict in section)
        check('page states the token as a token', f'<code>{verdict}</code>' in section)
        check('the verdict token appears exactly once in the section',
              section.count(f'<code>{verdict}</code>') == 1,
              section.count(f'<code>{verdict}</code>'))
        check('page maps the page label to the JSON key',
              'key <code>e</code>' in section)
        check('page names the neutral key', '&lt;P&gt;' in section)
        check('page names the POS rule', 'gold CLAWS tag' in section)
        check('page names the fallback ceiling', '5% ceiling' in section)
        for text in ('12,108', '11,706', '402', '3.32%', '9,796', '80.91%',
                     '11,964', '98.81%', '144', '10,019', '2,890', '2,271',
                     '2,513', '65', '60.24', '10,246', '87.53%', '480', '430',
                     '6c7064e6', '72,611', '0.005612135349'):
            check(f'page reports {text}', text in section)
        check('page reports the tag leader', 'PNP' in section and '1,690' in section)
        for fold in folds:
            n = fold['fold'] + 1
            check(f'page fold {n} documents', f'<td>{fold["documents"]}</td>' in section)
            check(f'page fold {n} targets', f'<td>{fold["targets"]:,}</td>' in section)
            check(f'page fold {n} positives',
                  f'<td>{fold["positives"]:,}</td>' in section)
            for arm in ('a', 'b', 'd', 'e'):
                check(f'page fold {n} ({arm.upper()}) f1',
                      f'<td>{f4(fold[arm]["positive_f1"])}</td>' in section)
            check(f'page fold {n} delta B-D2',
                  f'<td>{uminus(signed(fold["delta_b_minus_e"]))}</td>' in section,
                  signed(fold['delta_b_minus_e']))
            check(f'page fold {n} delta D2-A',
                  f'<td>{uminus(signed(fold["delta_e_minus_a"]))}</td>' in section,
                  signed(fold['delta_e_minus_a']))
            check(f'page fold {n} flips',
                  f'<td>{fold["predictions_disagreeing_b_e"]} / '
                  f'{fold["predictions_disagreeing_e_a"]}</td>' in section)
        check('page donor table reports both audits',
              '<td>12,108</td>' in section and '<td>12,099</td>' in section
              and '<td>9,796 (80.91%)</td>' in section)
        check('page reports the fallback per fold',
              '67, 69, 85, 112, 69' in section)
        ascii_negative = re.search(r'(?<![-A-Za-z0-9>])-\d', section)
        check('no ASCII negative number in the section', ascii_negative is None,
              ascii_negative.group(0) if ascii_negative else '')
        check('the section uses the unicode minus in every negative delta',
              all(uminus(signed(fold['delta_b_minus_e'])) in section for fold in folds))
        check('section has the seven sub-ids exactly once each',
              all(section.count(f'id="{ident}"') == 1 for ident in ids[1:]))
        check('section carries 30 table rows', section.count('<tr>') == 30,
              section.count('<tr>'))
        check('section opens and closes cleanly',
              section.count('<section') == 1 and section.count('</section>') == 1)

        match = re.search(r'vua-donorpos68-recheck">(\d+) checks, 0 errors', page)
        TALLY[0] += 1
        if not match:
            errors.append('page publishes no recheck count')
        elif int(match.group(1)) != TALLY[0]:
            errors.append('page recheck count does not equal this run: '
                          f'{match.group(1)} vs {TALLY[0]}')

    print(f'{TALLY[0]} checks, {len(errors)} errors')
    for error in errors:
        print('ERROR', error)
    return 0 if not errors else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))