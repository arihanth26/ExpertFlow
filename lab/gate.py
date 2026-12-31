"""Evaluate a single prespecified, balanced, paired experiment. Python gate.py pairs.csv.
Each row is one independent matched workload run. Time and p95 values must be positive.
Do not pool regimes with different target metrics. Tail sufficiency must be audited upstream.
"""
import numpy as np,csv,json,sys
def gate(rows):
    required='pair_id workload baseline_time candidate_time baseline_p95 candidate_p95 baseline_p99 candidate_p99 correct quality_ok memory_ok samples_ok'.split()
    if not rows or any(not str(r.get(k) or '').strip() for r in rows for k in required):
        raise ValueError('Missing rows or required columns')
    if len(set(r['pair_id'] for r in rows))!=len(rows):
        raise ValueError('Duplicate pair ID')
    if any(r[k] not in ['0','1'] for r in rows for k in required[-4:]):
        raise ValueError('Flags must be 0 or 1')
    if any(r['correct']=='0' or r['memory_ok']=='0' for r in rows):
        return {'decision':'reject_invalid'}
    v=np.array([[float(r[k]) for k in required[2:8]] for r in rows])
    if not np.isfinite(v).all() or v.min()<=0: raise ValueError('Invalid time')
    gain=100*(1-v[:,1]/v[:,0])
    tail=100*(v[:,3]/v[:,2]-1)
    tail99=100*(v[:,5]/v[:,4]-1)
    labels=np.array([r['workload'] for r in rows])
    groups=[np.where(labels==k)[0] for k in np.unique(labels)]
    if min(map(len,groups))<10 or any(r['samples_ok']=='0' or r['quality_ok']=='0' for r in rows):
        return {'decision':'inconclusive'}
    if len(set(map(len,groups)))>1: raise ValueError('Expected balanced strata')
    rng=np.random.default_rng(20261229)
    sims=np.zeros((10000,3))
    for g in groups:
        for start in range(0,10000,100):
            ix=rng.choice(g,(100,len(g)))
            sims[start:start+100]+=np.stack([gain[ix].mean(1),tail[ix].mean(1),tail99[ix].mean(1)],axis=1)/len(groups)
    low,high=np.percentile(sims,[2.5,97.5],axis=0)
    worst=min(gain[g].mean() for g in groups)
    ok=gain.mean()>=1 and low[0]>0 and high[1]<=2 and high[2]<=2 and worst>=-5
    return dict(decision='qualifies' if ok else 'retain_baseline',n=len(rows),
        savings_pct=float(gain.mean()),savings_interval=[float(low[0]),float(high[0])],
        p95_degradation_pct=float(tail.mean()),p95_interval=[float(low[1]),float(high[1])],
        p99_degradation_pct=float(tail99.mean()),p99_interval=[float(low[2]),float(high[2])],
        worst_class_savings_pct=float(worst))
if __name__=='__main__':
    with open(sys.argv[1]) as f: print(json.dumps(gate(list(csv.DictReader(f))),indent=2))
