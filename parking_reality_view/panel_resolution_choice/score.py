from freeze import *
from collections import defaultdict,Counter
from route import select,np
from prc_stats import calc
A='NRDSWQ'
def getsel(a,t,rr,oo,hh,gt):
    s=select(a,t,rr,oo,hh,gt)
    if a in 'RDSQ':assert len(s)==1 and s[0] in range(3)
    return s
def field(rout):
 sys.path.insert(0,str(ROOT/'overlap_evidence'))
 from points import evaluations,references,archive,assignments
 s=load(SST/'seal.json');_,rows=source('site');gr,rv=arrangements(rows);all_i=[i for i,x in enumerate(rows) if i in set(gr+rv)];assert len(all_i)==len(s['records']);pack={}
 for i,h in zip(all_i,s['records'],strict=True):
    raw=(SST/'predictions'/(str(i)+'.json')).read_bytes();assert sha(raw)==h;v=json.loads(raw);assert v['pix']==rows[i]['pixel'];pack[i]=v['counts']
 raw=(BASE/'ParkingDetectorQuality/field-counts-private.json').read_bytes();assert sha(raw)=='1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1';y=np.array(json.loads(raw)['truth'],int)[30:];assert y.shape==(94,3)
 rfs=references();cam={p:k for k,z in rfs.items() for p in z['all']};ev=defaultdict(list)
 for pt,f,t,_,label,_,_ in evaluations(archive()):ev[str(f)].append((pt,t,label))
 out={};assert set(ev)=={rows[i]['key']for i in rv}
 for a in A:
    cc=[];votes=[0,0,0]
    for j,i in enumerate(gr):
        z=pack[i];ss=getsel(a,j,rout['field'][j],z['O'],z['H'],y[j]);cc.append([z['H' if k in ss else 'O'][k] for k in range(3)])
        if a in 'RSDQ':votes[ss[0]]+=1
    v=np.asarray(cc);ae=np.abs(v-y);ds=np.diff(v,axis=0);dy=np.diff(y,axis=0);res=dict(votes=votes,cam_ae=ae.sum(0).tolist(),ae=int(ae.sum()),joint=int((ae==0).all(1).sum()),false_change=int(np.count_nonzero((ds!=0)&(dy==0))),p20=None)
    assert res['ae']==sum(abs(x-t)for zz,yy in zip(cc,y)for x,t in zip(zz,yy))
    if a!='Q':
        hit=tot=0
        for j,i in enumerate(rv):
            z=pack[i];r=rows[i];ss=getsel(a,j,rout['review'][j],[],[],[])
            for pt,t,label in ev[r['key']]:
                assert round(r['pts'],6)==t
                if label!='OCCUPIED':continue
                k=cam[pt];slot=int(k)-1;b=np.array(z['H' if slot in ss else 'O'][slot],float).reshape(-1,4);found,_=assignments((b/[864,486,864,486]).tolist(),rfs[k]['points'],'bottom20');hit+=int(pt in found);tot+=1
        assert tot==45;res['p20']=hit
    out[a]=res
 pr=load(ROOT/'reports/screen-scale-transfer/summary.json')['summary']
 for a,b in [('N','O'),('W','H')]:assert all(out[a][k]==pr[b][k] for k in ('ae','joint','false_change')) and out[a]['p20']==pr[b]['pos']['p20']
 return out
def public(rout):
 from bridge import arch,SETS
 from registry import meta_doc
 from geometry import allowed,boxes_xyxy
 sys.path.insert(0,str(ROOT/'mirror_compute'));from mirror import match
 s=load(MRC/'seal.json');pack={}
 for ds in SETS:
    info=meta_doc(arch(ds));ims={r['id']:r for r in info['images']};ann=defaultdict(list)
    for e in info['annotations']:ann[e['image_id']].append(e)
    for j,h in enumerate(s['records'][ds]):
        raw=(MRC/ds/(str(j)+'.json')).read_bytes();assert sha(raw)==h;z=json.loads(raw);k=z['key'];zone=ims[k]['annotationsRectangle'];gt=boxes_xyxy(ann[k]);gt=gt[allowed(gt,zone,False)];q={}
        for a in 'OH':
            bb=np.array(z['box'][a],float).reshape(-1,4);bb=bb[allowed(bb,zone,False)];q[a]=dict(n=1,gt=len(gt),pred=len(bb),tp=len(match(bb,gt,.5)),ae=abs(len(bb)-len(gt)))
        pack[(ds,j)]=q
 out={}
 for a in A:
    src={ds:Counter() for ds in SETS};votes=[0,0,0]
    for t,g in enumerate(bundles()):
        m=[pack[k]for k in g];ss=getsel(a,t,rout['public'][t],[x['O']['pred'] for x in m],[x['H']['pred'] for x in m],[x['O']['gt'] for x in m])
        if a in 'RSDQ':votes[ss[0]]+=1
        for k,(ds,_) in enumerate(g):src[ds].update(m[k]['H' if k in ss else 'O'])
    out[a]=dict(src=src,votes=votes)
 pr=load(ROOT/'reports/mirror-compute/summary.json')['groups']
 for a,b in [('N','O'),('W','H')]:
    for g,v in out[a]['src'].items():
        z=pr[g]['m'][b];assert (z['t50'],z['gt'],z['pred'])==(v['tp'],v['gt'],v['pred'])
 return out
def main():
 seal=load(ST/'seal.json');raw=(ST/'routes.json').read_bytes();assert sha(raw)==seal['routes'] and all(sha((P/n).read_bytes())==h for n,h in seal['code'].items());r=json.loads(raw);f=field(r);p=public(r);d=dict(field=f,public=p,code=seal['code'],checked=True);q=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',q);print('criteria/opportunity',q['criteria'],q['opportunity'])
 for a in A:print(a,f[a],q['public'][a]['all'])
if __name__=='__main__':main()
