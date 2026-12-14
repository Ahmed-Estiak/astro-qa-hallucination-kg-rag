import csv,collections
rows=list(csv.DictReader(open("outputs/scored/scored_runs_final.csv",encoding="utf-8")))
cells=collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    cell=(r['model'],r['system'],r['tcond'])
    cells[cell][r['qid']].append(r)
order=[('S0','none')]+[(s,t) for s in ('S1','S2','S3') for t in ('T0','T1','T2')]
out=[]
for m in ('A','B'):
  for s,t in order:
    key=[k for k in cells if k[0]==m and k[1].upper()==s and k[2] in (t,t.lower(),'none','None','')]
    key=[k for k in key if (s=='S0') or k[2]==t]
    assert len(key)==1,(m,s,t,key)
    qs=cells[key[0]]; assert len(qs)==176
    dist=collections.Counter(); lab_same=0; out_same=0; man_same=0
    for q,rs in qs.items():
        assert len(rs)==5
        c=sum(r['final_label']=='CORRECT' for r in rs); dist[c]+=1
        lab_same+= len({r['final_label'] for r in rs})==1
        out_same+= len({r['outcome'] for r in rs})==1
        if s=='S3': man_same+= len({r['manual_outcome'] for r in rs})==1
    maj=dist[3]+dist[4]+dist[5]
    out.append([m,s,t]+[dist[i] for i in range(6)]+[maj, round(100*maj/176,1), round(100*sum(i*dist[i] for i in range(6))/880,1), round(100*lab_same/176,1), round(100*out_same/176,1), round(100*man_same/176,1) if s=='S3' else ''])
w=csv.writer(open("results/correct_runs_per_question.csv","w",newline="",encoding="utf-8"))
w.writerow(["model","system","tcond","q0","q1","q2","q3","q4","q5","majority_correct","acc_majority","acc_runs","all5_same_label_pct","all5_same_outcome_pct","all5_same_manual_outcome_pct"])
w.writerows(out)
for o in out: print(o)
print(sorted({(r['system'],r['tcond']) for r in rows}))
