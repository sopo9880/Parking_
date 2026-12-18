from localio import *
from focus import *
from stats import calc
from collections import Counter,defaultdict
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
sys.path.insert(0,str(ROOT/'bay_anchor'));from anchor_data import data_for
from geometry import boxes_xyxy,allowed,bb,match
def empty():return dict(frames=0,missing=0,lost=0,gained=0,retained=0,neither=0,loc={a:Counter(truth=0,pred=0,hits=0) for a in 'NBT'},alert={k:{a:Counter(tp=0,tn=0,fp=0,fn=0,caught=0,random4=0,retained_flagged=0,baseline_hits_flagged=0) for a in 'NBT'} for k in 'ARW'})
def main():
 rows,gps=cohorts();seal=json.loads((STORE/'seal.json').read_bytes());assert all(digest((P/n).read_bytes())==v for n,v in seal['code'].items());res={g:empty() for g in ('CNR','UFPR05')};checks=0;ann={}
 for g,(_,te,_) in gps.items():
    rec=[(rows[i]['pixel'],i,str(rows[i]['key']),0) for i in te];lab,ann[g]=data_for(g,rec,'cars');tot=res['CNR' if g.startswith('cam') else 'UFPR05'];
    for j,i in enumerate(te):
        row=rows[i];w,h=row['size'];path=loc(g,i);assert digest(path.read_bytes())==seal['packets'][g][j];r=json.loads(path.read_bytes());assert r['pixel']==row['pixel'];t=tot['alert'];pred=r['condition'];side=r['side'];tot['frames']+=1
        for a,v in pred.items():
            for k,ls in v['alerts'].items():
                vals=alarms(v['v'],r['base'])[k];assert ls==vals
                for q,val in enumerate(vals):
                    gt=a=='B' and q%2==side;t[k][a]['tp' if gt and val else 'fn' if gt else 'fp' if val else 'tn']+=1
        key=str(row['key'])
        if key not in lab:tot['missing']+=1;continue
        zone,things=lab[key];gt=boxes_xyxy(things);gt=gt[allowed(gt,zone,False)];qq=quad(gt,w,h);ns={}
        for a,v in pred.items():
            boxes=np.array(v['box'],dtype=float).reshape(-1,4);b=boxes[allowed(boxes,zone,False)];s=bb(b,gt);mm=match(s,.5);opt=np.sum(maximum_bipartite_matching(csr_matrix(s>=.5),perm_type='column')>=0) if s.size else 0;assert len(mm)==opt;checks+=1;ns[a]=set(mm.values());z=tot['loc'][a];z.update(truth=len(gt),pred=len(b),hits=len(mm));
        lost=ns['N']-ns['B'];ret=ns['N']&ns['B'];add=ns['B']-ns['N'];tot['lost']+=len(lost);tot['retained']+=len(ret);tot['gained']+=len(add);tot['neither']+=len(gt)-len(ns['N']|ns['B']);
        for k,x in pred['B']['alerts'].items():
            z=t[k]['B'];z['caught']+=sum(x[qq[j]] for j in lost);z['random4']+=len(lost)*sum(x);z['retained_flagged']+=sum(x[qq[j]] for j in ret);z['baseline_hits_flagged']+=sum(x[qq[j]] for j in ns['N'])
    print('scored',g,len(te),flush=True)
 d=dict(by=res,checks=checks,engine=seal['engine'],code=seal['code'],annotation_hashes=ann);out=calc(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(out));print(out,flush=True);print({g:(q['lost'],q['gained'],q['retained'],q['alert']['R']['B'],q['loc']) for g,q in res.items()},flush=True)
if __name__=='__main__':main()

