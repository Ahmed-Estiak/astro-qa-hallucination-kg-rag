"""Smallest difference that the exact McNemar test can declare significant (n = 176) for given
numbers of discordant questions, at alpha/18 (first Holm step) and alpha (last step); power by
simulation for a given true difference and discordant rate. Also RQ2 by reasoning type with discordant
counts and Newcombe CI (code: method 8 = square-and-add Wilson, uncorrected phi)."""
import csv, json, math, random, collections, sys
sys.path.insert(0, '.')
from src.analysis.stats import mcnemar, paired_difference_ci
N = 176
def min_diff(D, alpha):
    for k in range(D + 1):          # b - c = D - 2*min
        m = (D - k) // 2 if (D - k) % 2 == 0 else None
    for d in range(0, D + 1):
        if (D - d) % 2: continue
        c = (D - d) // 2; b = D - c
        if mcnemar(b, c).p_value <= alpha: return d
    return None
print('D, min b-c (pp) at 0.05/18, at 0.05')
for D in (10, 15, 20, 25, 30, 35, 40, 50):
    a, b = min_diff(D, 0.05 / 18), min_diff(D, 0.05)
    print(D, a, round(100 * a / N, 1) if a is not None else '-', b, round(100 * b / N, 1))
def power(diff_pp, disc_rate, alpha, sims=4000, seed=1):
    rnd = random.Random(seed); pb = (disc_rate + diff_pp / 100) / 2; pc = (disc_rate - diff_pp / 100) / 2
    hit = 0
    for _ in range(sims):
        b = c = 0
        for _ in range(N):
            u = rnd.random()
            if u < pb: b += 1
            elif u < pb + pc: c += 1
        hit += mcnemar(b, c).p_value <= alpha
    return hit / sims
for rate in ():
    for diff in (5, 7, 9, 11, 13):
        print('disc rate', rate, 'diff', diff, 'power@0.05/18', round(power(diff, rate, 0.05 / 18), 2), 'power@0.05', round(power(diff, rate, 0.05), 2))
# observed discordant counts of the 18 confirmatory comparisons
print(open('results/confirmatory.csv', encoding='utf-8').readline().strip())
for r in csv.DictReader(open('results/confirmatory.csv', encoding='utf-8')):
    print({k: r[k] for k in r if k in ('model', 'comparison', 'arm_a', 'arm_b', 'b', 'c', 'only_a', 'only_b', 'diff', 'p_holm', 'n')})

# ---- RQ2 by reasoning type ----
qs = {r['qid']: r for r in csv.DictReader(open('data/questions.csv', encoding='utf-8')) if r['split'] != 'dev-tune'}
maj = collections.defaultdict(list)
for r in csv.DictReader(open('outputs/scored/scored_runs_final.csv', encoding='utf-8')):
    if r['system'] in ('S2', 'S3') and r['tcond'] == 'T0': maj[(r['qid'], r['model'], r['system'])].append(r['final_label'] == 'CORRECT')
corr = {k: sum(v) >= 3 for k, v in maj.items()}
types = ['Single-Entity Lookup', 'Temporal', 'Comparison', 'Filtering', 'List/Ranking', 'False Premise']
out = []
for m in 'AB':
    for t in types:
        Q = [q for q in qs if t in json.loads(qs[q]['reasoning_types'])]
        a = sum(corr[(q, m, 'S2')] and corr[(q, m, 'S3')] for q in Q); b = sum(corr[(q, m, 'S2')] and not corr[(q, m, 'S3')] for q in Q)
        c = sum(not corr[(q, m, 'S2')] and corr[(q, m, 'S3')] for q in Q); d = len(Q) - a - b - c
        diff, lo, hi = paired_difference_ci(a, c, b, d)   # S3 minus S2
        out.append([m, t, len(Q), a + b, a + c, round(100 * diff, 1), round(100 * lo, 1), round(100 * hi, 1), b, c, round(mcnemar(b, c).p_value, 3)])
        print(out[-1])
w = csv.writer(open('results/rq2_types_ci.csv', 'w', newline='', encoding='utf-8'))
w.writerow(['model', 'type', 'n', 's2_correct', 's3_correct', 'diff_s3_minus_s2_pp', 'ci_low', 'ci_high', 'only_s2', 'only_s3', 'p_exact']); w.writerows(out)
