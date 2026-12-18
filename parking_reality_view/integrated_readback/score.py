"""Trusted local scoring after timing seal. No mask, position, per-bundle key or order published."""
import json,hashlib,os,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from stats import q,gain,summary,OUT
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import inventory,group,put,sha,canonical,LAB
from fingerprints import add
from design import choose
STORE=Path(os.environ.get('IRB01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingIntegratedReadback20261218'))
def get(p):return json.loads(p.read_bytes())
def main():
    seal=get(STORE/'seal.json');assert seal['code']=={k:sha((HERE/k).read_bytes()) for k in seal['code']}
    rows=inventory();pools={k:[] for k in 'cdnu'};ref={};mc={};all_y={'Y':hashlib.sha256()}
    for i,r in enumerate(rows):
        v=get(LAB/'public'/f'{i:04d}-0.json');assert v['pixel']==r['pixel'] and v['index']==i
        a=v['out'];add(all_y,a,bytes.fromhex(r['pixel']))
        key='c' if r['source']=='cnr' and group(r)!='cam1' else 'n' if group(r)=='night' else 'd' if group(r)=='day' else 'u' if r['source']=='pk_camera' else None
        if key:pools[key].append((r['pixel'],i))
        ref[i]=sha(canonical({'boxes':a['boxes']['Y'],'masks':a['masks']['Y']}));mc[i]=len(a['masks']['Y'])
    oldhash=get(ROOT/'reports/vehicle-masks/public-fingerprints.json')['methods']['Y'];assert all_y['Y'].hexdigest()==oldhash
    d={g:{k:{n:[] for n in ('ms','cpu','mib')} for k in 'SRG'} for g in ('cdn','cud')};base={};obs=defaultdict(set);same=total=matches=0
    hp=hashlib.sha256();batch_dim=defaultdict(list);ids=set();size_check=0
    for seq,(g,items) in enumerate(choose(pools)):
        src=STORE/'records'/f'{seq:03d}.json';hp.update(hashlib.sha256(src.read_bytes()).digest());z=get(src)
        assert g==z['lab'] and z['ids']==items and z['ref']==[ref[i] for i in items] and z['masks']==[mc[i] for i in items]
        ids.update(items);batch_dim[g].append([[e[k]['ms'] for k in 'SG'] for e in z['reps']]);assert len(z['reps'])==5
        for a in z['reps']:
            assert set(a)==set('SRG')
            for k,v in a.items():
                assert len(v['digest'])==len(v['size'])==3 and v['ms']>0 and min(v['size'])>0
                if v['digest']==a['S']['digest']:assert v['size']==a['S']['size'];size_check+=1
                for j,i in enumerate(items):
                    base.setdefault(i,a['S']['digest'][j]);obs[i].add(v['digest'][j]);same+=int(v['digest'][j]==base[i]);matches+=int(v['digest'][j]==ref[i]);total+=1
                for metric,val in [('ms',v['ms']),('cpu',v['cpu']),('mib',v['peak']/2**20)]:d[g][k][metric].append(val)
    assert hp.hexdigest()==seal['data'] and len(ids)==120 and all(len(d[g][k]['ms'])==150 for g in d for k in 'SRG')
    stats=dict(unique=len(ids),ref_equal=sum(base[i]==ref[i] for i in ids),total_output=total,equal_output=same,equal_past_output=matches,unstable_photos=sum(len(v)>1 for v in obs.values()),size_checks=size_check,unique_masks=sum(mc[i] for i in ids),distribution={g:{k:{a:sorted(v) for a,v in m.items()} for k,m in t.items()} for g,t in d.items()})
    initial=summary(stats);tested=0
    for g in d:
        for m in d[g].values():
            for n,v in m.items():
                for p in (.5,.95):assert abs(q(v,p)-float(np.quantile(v,p)))<1e-8;tested+=1
    arr=np.stack([batch_dim['cdn'],batch_dim['cud']],axis=1);assert arr.shape==(30,2,5,2)
    rng=np.random.default_rng(37282);val=[]
    for _ in range(5000):
        pick=rng.integers(30,size=30);med=np.median(arr[pick].reshape(-1,2),axis=0);val.append(gain(*med))
    assert abs(gain(*np.median(arr.reshape(-1,2),axis=0))-initial['gain_S_G'])<1e-8
    stats.update(bootstrap_gain=[q(val,.025),q(val,.975)],quantiles_crosschecked=tested)
    put(OUT/'measurements.json',canonical(stats));put(OUT/'summary.json',canonical(initial));put(OUT/'seal.json',canonical(dict(**seal,historical=oldhash)));print(json.dumps(initial),flush=True);print('confidence',stats['bootstrap_gain'],'equal',same,total,'vs reference',matches,'masks',stats['unique_masks'],flush=True)
if __name__=='__main__':main()
