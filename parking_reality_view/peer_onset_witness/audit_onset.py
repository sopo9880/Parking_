"""Independent brute-force time selection, tally, and gate reconstruction. Shares only pinned source/annotation loaders and frozen fitted geometry."""
from common import *
def check():
    m,src,days=inputs();maps,truth=refs(m);f=C/'frozen.json';res=json.loads((O/'results.json').read_bytes());assert sha(f)==res['seal']==(C/'seal.txt').read_text()
    rows={(c,day,a,b):q for c,day,a,b,q in json.loads(f.read_bytes())}
    exp={};cc=Counter();checks=0;slotschecked=0
    for tri in TRIOS:
        link,size=links_for(tri,m['-'.join(map(str,tri))])
        for c in tri:
            for day in days:
                endpoints=src.get((c,day),{});ss=sorted(endpoints)
                for i in range(1,len(ss)):
                    a,b=ss[i-1:i+1]
                    if not 10<=b-a<=35:continue
                    flags=rows.pop((c,day,a,b));cc['pairs']+=1;n=size[c];u=truth.get((c,day,a));v=truth.get((c,day,b));lab=u is not None and v is not None
                    cc['labelled_pairs' if lab else 'missing_label_pairs']+=1
                    if lab:
                        mapped=set(maps[c][0].values());ar={k for k in u if (u[k],v[k])==(0,1)}
                        cc['all_official_arrivals']+=len(ar);cc['unassigned_arrivals']+=len(ar-mapped);cc['unlinked_anchor_pairs']+=n-len(mapped)
                    obs={}
                    for k in tri:
                        if k==c:continue
                        sk=src[k,day];prev=[t for t in sk if a-5<=t<=a];now=[t for t in sk if b-5<=t<=b]
                        if prev and now and max(prev)!=max(now):obs[k]=(sk[max(prev)],sk[max(now)])
                    for j in range(n):
                        H=int(j not in endpoints[a] and j in endpoints[b]);absent=j not in endpoints[a] and j not in endpoints[b]
                        pos=[]
                        for shift in (0,1):
                            cells=set((k,(l+shift)%size[k]) for k,l,_ in link[c].get(j,[]) if k in obs)
                            bits=[(int(l in obs[k][0]),int(l in obs[k][1])) for k,l in cells]
                            pos.append((bool(bits),bool(bits) and sum(y for x,y in bits)==len(bits),bool(bits) and set(bits)=={(0,1)}))
                        w,current,new=pos[0];ee=[H,int(H or (absent and current)),int(H or (absent and new)),int(H or (absent and pos[1][2])),int(w)]
                        assert ee==[int(z[j]) for z in flags];checks+=5
                        if lab:
                            for split,mp in zip(('all','strict'),maps[c]):
                                if j not in mp:continue
                                k=mp[j];cat={(0,0):'empty',(0,1):'arrival',(1,0):'departure',(1,1):'occupied'}[(u[k],v[k])]
                                slotschecked+=1
                                for gp in ('all','g'+str(1+(c-1)//3)):
                                    for arm,on in zip(('P0','P1','P2','N','paired','truth'),ee+[True]):
                                        if on:exp.setdefault((split,gp,arm),Counter())[cat]+=1
    assert not rows and cc==res['coverage']
    for split,gps in res['counts'].items():
        for g,v in gps.items():
            for arm,z in v.items():assert Counter(z)==exp.pop((split,g,arm),Counter())
    assert not exp
    groups=res['counts']['all']
    def diff(k,p,y):
        z=groups[k];return z[p].get(y,0)-z['P0'].get(y,0)
    def errors(k,p):return sum(diff(k,p,t) for t in ['empty','occupied','departure'])
    t=diff('all','P2','arrival');u=diff('all','P1','arrival');n=diff('all','N','arrival');f=errors('all','P2');d=errors('all','P1')
    c=[t>=25,t>=f,u>0 and t/u>=.6,d>0 and f/d<=.5,len([k for k in ['g1','g2','g3'] if diff(k,'P2','arrival')])>=2,t>n]
    assert c==res['criteria'];out=dict(mismatches=0,prediction_bits=checks,scored_anchor_intervals_including_strict_subset=slotschecked,criteria_rechecked=len(c),frame_pairs=cc['pairs']);dump(O/'audit.json',out);print(out)
if __name__=='__main__':check()
