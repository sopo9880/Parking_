"""Public aggregate arithmetic; no individual predictions or human labels needed."""
from pathlib import Path
import json,random,math
OUT=Path(__file__).resolve().parents[1]/'reports'/'observation-map'
METHODS=('U','Y','C','H','M','D','Q')
def total(blocks,k):return [sum(b[k][i] for b in blocks) for i in range(4)]
def rate(n,d):return n/d if d else 0.
def f1(a):return rate(2*a[3],a[1]+a[2])
def err(a):return a[1]+a[2]-2*a[3]
def stat(blks):
    totals={k:total(blks,k) for k in METHODS};all_=totals['M'][0];m=totals['M'];d=totals['D'];q=totals['Q'];assert d[0]==q[0]
    return dict(images=sum(b['images'] for b in blks),cells=all_,positives=m[1],known=d[0],coverage=rate(d[0],all_),uniformly_missed=d[1]-d[3],unknown_truth=m[1]-d[1],errors={k:err(v) for k,v in totals.items()},f1={k:f1(v) for k,v in totals.items()},d_error_reduction=rate(err(q)-err(d),err(q)))
def summarize(src):
    blocks=src['blocks'];r=random.Random(42319)
    groups={'CNR':[g for g in sorted(blocks) if g.startswith('cam') and g!='cam1'],'NDIS':['day','night'],'Dev':['cam1']}
    out={}
    for g,keys in groups.items():
        pool=[b for k in keys for b in blocks[k]];v=stat(pool)
        # CNR resamples cameras, NDIS resamples sequence blocks within lighting stratum.
        if g=='CNR':rows=[[stat(blocks[k]) for k in keys]]
        else:rows=[[stat([b]) for b in blocks[k]] for k in keys]
        ci=[]
        for _ in range(10000):
            sel=[r.choice(stratum) for stratum in rows for _ in stratum]
            delta=sum(z['errors']['Q']-z['errors']['D'] for z in sel);cells=sum(z['cells'] for z in sel);ci.append(1000*rate(delta,cells))
        ci.sort();v['error_reduction_per1000_ci']=[ci[249],ci[9749]];out[g]=v
    out['subgroups']={k:stat(v) for k,v in blocks.items()}
    a=[out['CNR'],out['NDIS']];out['gates']=[all(v['coverage']>=.85 for v in a),all(v['d_error_reduction']>=.10 for v in a),all(v['error_reduction_per1000_ci'][0]>0 for v in a),all(v['f1']['M']-v['f1']['U']>=.005 for v in a),all(v['f1']['H']-v['f1']['M']<=.01 for v in a)]
    return out
def main():
    src=json.loads((OUT/'counts.json').read_bytes());out=summarize(src);(OUT/'summary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n','utf8')
    for g in ('CNR','NDIS','Dev'):print(g,out[g])
    print('gates',out['gates'])
if __name__=='__main__':main()

