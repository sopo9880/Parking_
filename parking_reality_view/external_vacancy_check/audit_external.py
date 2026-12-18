from localio import R,C,O,sha,dump
import json,sys,numpy as np
from collections import Counter
from geometry_check import pair
sys.path.insert(0,str(R/'bay_anchor'));from anchor_data import data_for
def main():
    f=C/'frozen.json';res=json.loads((O/'results.json').read_bytes());assert sha(f)==res['frozen_sha256'];images=0;decisions=0;sets=0
    for g,z in json.loads(f.read_bytes()).items():
        b=np.asarray(z['anchors']);pos=(b[:,:2]+b[:,2:])*[640,360]
        rows=z['rows'];labs,_=data_for(g,[(None,0,str(r['uid']),1) for r in rows],'spots')
        tot={s:Counter() for s in 'BVQ'};by=Counter()
        for r in rows:
            assert set(r['V'])<=set(r['B']) and set(r['Q'])<=set(r['B']) and len(r['V'])==len(r['Q'])
            if str(r['uid']) not in labs:continue
            within,correct,free=pair(pos,*labs[str(r['uid'])]);by['true_vacant']+=free;images+=1;sets+=3
            for s in 'BVQ':
                tot[s]['selected']+=len(r[s])
                for i in r[s]:
                    k='outside' if i not in within else 'unmatched' if i not in correct else 'occupied' if correct[i] else 'vacant'
                    tot[s][k]+=1;decisions+=1
        assert by['true_vacant']==res['sites'][g]['ground_truth']['true_vacant']
        assert all(tot[s]==Counter(res['sites'][g]['methods'][s]) for s in 'BVQ')
    out=dict(frames=images,condition_sets=sets,report_decisions=decisions,mismatches=0);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()
