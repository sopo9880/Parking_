from observe import *
from point import reg_error,lower,ref_hist,np
from bridge import arch,SETS
from registry import meta_doc
sys.path.insert(0,str(LAB/'deps'));sys.path.insert(0,str(ROOT/'batch_isolation'))
from bis_match import matches
from geometry import allowed,boxes_xyxy,polygon,bb,match
from collections import defaultdict,Counter
from lcp_stats import A,calc
def main():
 s=json.loads((ST/'seal.json').read_bytes());data=(ST/'points.json').read_bytes();assert s['prior']==LOCK and s['records']==sha(data) and all(sha((P/n).read_bytes())==v for n,v in s['code'].items());rows=json.loads(data);assert len(rows)==128
 photos={};errs={};chk=0
 for ds in SETS:
    info=meta_doc(arch(ds));imgs={r['id']:r for r in info['images']};ann=defaultdict(list)
    for a in info['annotations']:ann[a['image_id']].append(a)
    photos[ds]=[];errs[ds]={a:[] for a in A}
    for r in [v for v in rows if v['source']==ds]:
        k=r['key'];meta=imgs[k];zone=meta['annotationsRectangle'];items=ann[k];g0=boxes_xyxy(items);p0=np.array(r['boxes'],float).reshape(-1,4);ii=np.flatnonzero(allowed(g0,zone,False));pp=np.flatnonzero(allowed(p0,zone,False));gt,pb=g0[ii],p0[pp];v=bb(gt,gt,True);np.fill_diagonal(v,0);near=(v>=.10).any(1)
        refs=[polygon(items[i]['segmentation'],(720,1280)) for i in ii];small=[v.area<1024 for v in refs];pair=match(bb(pb,gt),.50);other=matches(pb,gt,.50);assert pair==other
        def acc(n):return dict(gt=int(n),match=0,**{a+b:0 for a in A for b in ['hit','alt','missing']})
        z=dict(all=acc(len(ii)),near=acc(near.sum()),small=acc(sum(small)))
        for i,j in pair.items():
            ref=refs[j];t1=lower(ref.p,ref.x,ref.y,.1);t2=lower(ref.p,ref.x,ref.y,.2);assert t1==ref_hist(ref.p,ref.x,ref.y,.1) and t2==ref_hist(ref.p,ref.x,ref.y,.2);chk+=2
            subs=['all']+(['near'] if near[j] else [])+(['small'] if small[j] else [])
            for b in subs:z[b]['match']+=1
            for a in A:
                ans=r['points'][a][pp[i]];e=reg_error(ans,t1,gt[j]);f=reg_error(ans,t2,gt[j])
                if e is not None:errs[ds][a].append(int(round(e*1e6)))
                for b in subs:
                    z[b][a+'hit']+=int(e is not None and e<=.05);z[b][a+'alt']+=int(f is not None and f<=.05);z[b][a+'missing']+=int(e is None)
        photos[ds].append(z)
    for a in A:errs[ds][a].sort()
 d=dict(photos=photos,errors=errs,code=s['code'],prior=LOCK,sealed=512,crosschecked=chk);q=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',q);print('ci,criteria,verified refs',q['ci'],q['criteria'],chk)
 for s,gs in q['groups'].items():
    z=gs['all'];print(s,'gt/matched',z['gt'],z['match'],[(a,z[a+'hit'],round(z[a+'hitrate']*100,2),round(z[a+'coverage']*100,2),round(z[a+'p90']*100,2),round(z[a+'altrate']*100,2),z[a+'missing'])for a in A]);print('near/small',[(k,gs[k]['match'],round(100*gs[k]['Bhitrate'],2),round(100*gs[k]['Ehitrate'],2)) for k in ('near','small')])
if __name__=='__main__':main()
