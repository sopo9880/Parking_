import numpy as np
def calc(d):
    z={};boot={};idx=np.random.default_rng(8702).integers(0,12,(20000,12))
    for cond in ('N','S'):
        units=[d['scenes'][str(j)][cond] for j in sorted(map(int,d['scenes']))];z[cond]={};rec={}
        for k in 'KUJM':
            pr=np.array([v[k]['hits']/max(1,v[k]['reports']) for v in units]);r=np.array([v[k]['hits']/max(1,v['moving']) for v in units]);fp=np.array([v[k]['slow']/max(1,v['slow']) for v in units]);rec[k]=r
            z[cond][k]=dict(precision=float(pr.mean()),recall=float(r.mean()),false_slow=float(fp.mean()),hits=sum(v[k]['hits'] for v in units),reports=sum(v[k]['reports'] for v in units),moving=sum(v['moving'] for v in units),unseen=sum(v['moving']-v['seen_moving'] for v in units),slow_reports=sum(v[k]['slow'] for v in units))
        boot[cond]=np.percentile((rec['U']-rec['K'])[idx].mean(1),[2.5,97.5]).tolist()
    n,s=z['N'],z['S'];crit=[n['U']['recall']>=n['K']['recall']+.05,s['U']['recall']>=s['K']['recall']+.08,all(v['U']['precision']>=v['K']['precision']-.03 for v in z.values()),all(v['U']['false_slow']<=.01 for v in z.values()),all(v[0]>0 for v in boot.values()),s['U']['recall']>s['J']['recall'] and s['U']['precision']>=s['J']['precision']-.01]
    return dict(methods=z,paired_interval=boot,criteria=crit,passed=sum(crit))
