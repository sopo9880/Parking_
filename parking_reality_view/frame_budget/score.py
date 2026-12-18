"""Label-side evaluator. Each committed seal is verified BEFORE opening labels."""
import json,sys,hashlib,base64
from collections import Counter,defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from pack_scene import public,which,OUT,path,ROOT,LEVEL,COST
from codec import pack,unpack,quality
from check_decoder import alternate
from corpus import BASE,VM,LAB
sys.path.insert(0,str(VM));sys.path.insert(0,str(LAB/'deps'))
from registry import get_refs
from geometry import Patch,polygon,blob,boxes_xyxy,allowed,overlaps,match
CHANNELS=('F','U','S','K','S80','R80','K80')
def data(stage):
    h=hashlib.sha256();rows=[];batch=[]
    for i,row,g,o in public():
        rows.append(row)
        if which(row,g)!=stage:continue
        b=path(i).read_bytes();h.update(hashlib.sha256(b).digest());f=json.loads(b)
        if f['pixel']!=row['pixel']:raise ValueError('wrong scene')
        batch.append((row,g,o['boxes']['Y'],o['masks']['Y'],f))
    seal=json.loads((OUT/(stage+'-seal.json')).read_text('utf8'))
    assert h.hexdigest()==seal['digest'] and len(batch)==sum(seal['frames'].values())
    return rows,batch
def cardinality(mat,cut):
    if min(mat.shape)==0:return 0
    return int((maximum_bipartite_matching(csr_matrix(mat>=cut),perm_type='column')>=0).sum())
def metrics(row,boxes,items,f,ref):
    shape=row['size'][::-1];zone=ref['zone'];entries=ref['items']
    gids=np.flatnonzero(allowed(boxes_xyxy(entries),zone,False))
    gt=[polygon(entries[j]['segmentation'],shape) for j in gids]
    small={j for j,r in enumerate(gt) if r.area<1024}
    use=np.flatnonzero(allowed(np.asarray(boxes,float).reshape(-1,4),zone,False))
    orig=[blob(it,shape) for it in items]
    decoded=[[] for _ in LEVEL];q=[[] for _ in LEVEL];sizes=[[] for _ in LEVEL]
    for idx,(oo,opts) in enumerate(zip(orig,f['options'],strict=True)):
        for j,k in enumerate(LEVEL):
            if opts:
                p=base64.b64decode(opts[j],validate=True);x,y,m=unpack(p,k)
                assert np.array_equal(m,alternate(p,k)) and (x,y)==(oo.x,oo.y)
                v=Patch(x,y,m);val=round(quality(oo.p,m)*1e6)
                assert val==round(np.count_nonzero(m&oo.p)/np.count_nonzero(m|oo.p)*1e6)
                assert len(p)==COST[j]
            else:v=oo;val=0
            decoded[j].append(v);q[j].append(val);sizes[j].append(len(p) if opts else 12)
    mats=[overlaps([a[j] for j in use],gt) for a in [orig,*decoded]]
    result={};sets={};non=f['nonempty'];nr=len(non)
    for t in CHANNELS:
        if t=='F':mat=mats[0];iq=nr*1000000;total=sum(len(pack(o.p,'L',xy=(o.x,o.y))) if o.area else 12 for o in orig);lv=Counter()
        else:
            levels=[0]*len(orig)
            for idx,b in zip(non,f['choices'][t],strict=True):levels[idx]=b
            mat=np.array([mats[levels[j]+1][i] for i,j in enumerate(use)]).reshape(len(use),len(gt))
            total=sum(sizes[lv][i] for i,lv in enumerate(levels));iq=sum(q[lv][i] for i,lv in enumerate(levels))
            budget=f['cap80' if t.endswith('80') else 'cap']+12*f['empty']
            assert total<=budget and len(levels)==len(orig)
            lv=Counter(levels[i] for i in non)
        found={}
        for n,cut in ((50,.50),(75,.75)):
            m=match(mat,cut);assert len(m)==cardinality(mat,cut);found[n]=set(m.values())
        sets[t]=found[75]
        result[t]=Counter(images=1,gt=len(gt),small=len(small),smallTP=len(small&sets[t]),pred=len(use),raw=len(orig),nonempty=nr,iq=iq,bytes=total,tp50=len(found[50]),tp75=len(sets[t]),level8=lv[0],level16=lv[1],level20=lv[2])
    for t in CHANNELS:
        for base in ('U','F'):
            result[t]['gainedVs'+base]=len(sets[t]-sets[base]);result[t]['lostVs'+base]=len(sets[base]-sets[t])
    return result
def run(stage):
    rows,batch=data(stage)
    refs=get_refs(rows) # includes pinned annotation archive digests
    groups=defaultdict(lambda:defaultdict(Counter)); blocks=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)));skips=Counter()
    for row,g,boxes,items,f in batch:
        ref=refs.get((row['source'],row['key']))
        if ref is None:skips[g]+=1;continue
        stats=metrics(row,boxes,items,f,ref)
        for t,v in stats.items():
            groups[g][t].update(v);blocks[g][str(ref['block'])][t].update(v)
    # Consecutive anonymous block indices, no frame IDs, original dates, or raw masks.
    blind={g:[{t:dict(x) for t,x in d[k].items()} for k in sorted(d)] for g,d in blocks.items()}
    ans=dict(stage=stage,groups=groups,blocks=blind,skipped=skips)
    (OUT/(stage+'.json')).write_text(json.dumps(ans,sort_keys=True,separators=(',',':'))+'\n','utf8')
    print(stage,'groups',[(g,rr['K']['images'],rr['K']['gt']) for g,rr in groups.items()],'missing',dict(skips))
if __name__=='__main__':run(sys.argv[1])
