"""Causes of insufficient S3 evidence (manual Fact Covered = no), evaluation set, per temporal condition.
Evidence is identical across models/repeats -> model A repeat 0. Needed facts = mapped_fact_ids (generous lists).
Cause (first match): removed_by_time (T1/T2, sufficient under T0); no_facts; needed_entity_missing
(no needed entity among sent facts); needed_attribute_missing (needed entities sent, but none of the needed
(entity, attribute) pairs); incomplete (some needed (entity, attribute) pairs sent, not enough)."""
import csv, json, collections
fb = {r['fact_id']: r for r in csv.DictReader(open('data/kg/fact_bank.csv', encoding='utf-8'))}
qs = {r['qid']: r for r in csv.DictReader(open('data/questions.csv', encoding='utf-8'))}
rows = [r for r in csv.DictReader(open('outputs/scored/scored_runs_final.csv', encoding='utf-8'))
        if r['system'] == 'S3' and r['model'] == 'A' and r['repeat_index'] == '0']
cov = {(r['qid'], r['tcond']): r['fact_covered'] for r in rows}
ev = {(r['qid'], r['tcond']): json.loads(r['evidence_ids'] or '[]') for r in rows}
def needed(q):
    s = qs[q]['mapped_fact_ids']
    try: ids = json.loads(s)
    except Exception: ids = [x.strip() for x in s.replace(';', ',').split(',') if x.strip()]
    return [i for i in ids if i in fb]
out = []
for (q, t), c in sorted(cov.items()):
    if c != 'no': continue
    sent, need = ev[(q, t)], needed(q)
    se = {fb[i]['entity'] for i in sent if i in fb}; sp = {(fb[i]['entity'], fb[i]['attribute']) for i in sent if i in fb}
    ne = {fb[i]['entity'] for i in need}; np_ = {(fb[i]['entity'], fb[i]['attribute']) for i in need}
    if t != 'T0' and cov.get((q, 'T0')) == 'yes': cause = 'removed_by_time'
    elif not sent: cause = 'no_facts'
    elif not (ne & se): cause = 'needed_entity_missing'
    elif not (np_ & sp): cause = 'needed_attribute_missing'
    else: cause = 'incomplete'
    out.append(dict(qid=q, split=qs[q]['split'], tcond=t, cause=cause, n_sent=len(sent), n_needed=len(need),
                    needed_sent=len(set(need) & set(sent)), needed_entities=len(ne), needed_entities_sent=len(ne & se),
                    question=qs[q]['question']))
w = csv.DictWriter(open('results/s3_insufficiency_causes.csv', 'w', newline='', encoding='utf-8'), fieldnames=list(out[0]))
w.writeheader(); w.writerows(out)
for t in ('T0', 'T1', 'T2'):
    c = collections.Counter(o['cause'] for o in out if o['tcond'] == t)
    print(t, sum(c.values()), dict(c))
