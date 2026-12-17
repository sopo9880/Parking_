"""Separate frame reconstruction, floor-based point assignment and paired resampling."""
import itertools, os, sys, math
from collections import Counter
from types import SimpleNamespace
import numpy as np
import yaml
from settings import (SCENES, VIEWS, KINDS, METHODS, offline, need, read, write, store,
                      inputs, private_file, digest, MAP_PIN)
from scene_lm import sensor, camera, TYPES
from predict import hash_rows


def alternate_first(paths):
    scene=read(paths['scene'])
    agents=read(paths['agents'])
    static=read(paths['obstacles'])
    states=read(paths['instances'])
    objects=[]
    for key in sorted(scene['agents']):
        agent=agents[key]
        r=states[agent['first_instance']]
        if agent['type'] in TYPES and r['frame_token']==scene['first_frame']:
            objects.append([r['coords'],r['heading'],agent['size']])
    for key in sorted(scene['obstacles']):
        a=static[key]
        if a['type'] in TYPES:
            objects.append([a['coords'],a['heading'],a['size']])
    marks=[]
    for xy,t,(l,w) in objects:
        t=t%math.pi
        cs,sn=math.cos(t),math.sin(t)
        uv=np.array([[-l,-w],[l,-w],[l,w],[-l,w]])/2
        marks.append(uv@np.array([[cs,sn],[-sn,cs]])+xy)
    return np.array([v[0] for v in objects]),np.array(marks)


class Grade:
    def __init__(self):
        ref=store()/'parking_map.yml'
        need(digest(ref)==MAP_PIN,'map')
        raw=yaml.safe_load(ref.read_bytes())
        self.blocks=[]
        self.size=0
        for name,b in raw['PARKING_AREAS'].items():
            for a in b['areas']:
                tl,_,br,_=a['coords'] or b['bounds']
                h,w=a['shape']
                self.blocks.append((self.size,tl,br,w,h))
                self.size+=h*w
        self.paths=[(r['bounds'][0],r['bounds'][1]) for r in raw['WAYPOINTS'].values()]

    def index(self,x,y):
        for start,(x0,y0),(x1,y1),w,h in self.blocks:
            if x0<=x<=x1 and y1<=y<=y0:
                u=(x-x0)/(x1-x0)*w
                v=(y-y0)/(y1-y0)*h
                col,row=min(w-1,math.floor(u)),min(h-1,math.floor(v))
                return start+row*w+col,abs(u-col-.5),abs(v-row-.5)
        return None,1,1

    def lane(self,x,y):
        for (x0,y0),(x1,y1) in self.paths:
            a,b=x-x0,y-y0
            c,d=x1-x0,y1-y0
            z=c*c+d*d
            s=min(1,max(0,(a*c+b*d)/z)) if z else 0
            if math.hypot(a-c*s,b-d*s)<=1.5:
                return True
        return False

    def score(self,f,kind):
        H=f['camera']
        def actual(m):
            points=f[kind+'_'+m]
            v=np.vstack((points.T,np.ones(len(points))))
            inv=np.linalg.solve(H,v)
            return (inv[:2]/inv[2]).T.tolist()
        def good(d):return d[0] is not None and d[1]<=.4 and d[2]<=.35
        obs=[self.index(*p) for p in actual('O')]
        seen={d[0] for d in obs}-{None}
        direct={d[0] for d in obs if good(d)}
        occupied={self.index(*p)[0] for p in f['world']}-{None}
        target=set(range(self.size))-seen
        natural=target-occupied
        scope=dict(input=len(obs),pre=len(f['world']),cells=self.size,seen=len(seen),
                   direct=len(direct),missing=len(target),natural=len(natural))
        winners={}
        methods={}
        for m in METHODS:
            rows=actual(m)
            freq=Counter()
            complete=direct.copy()
            ok=set()
            tight=set()
            for x,y in rows:
                k,u,v=self.index(x,y)
                if good((k,u,v)):
                    complete.add(k)
                if k is None:
                    freq['outside']+=1
                    freq['lane']+=int(self.lane(x,y))
                elif k in seen:
                    freq['seen']+=1
                elif not good((k,u,v)):
                    freq['edge']+=1
                else:
                    if k in ok:
                        freq['repeat']+=1
                    ok.add(k)
                    if max(u,v)<=.25:
                        tight.add(k)
            methods[m]=dict(pred=len(rows),hit=len(ok),whole=len(complete),strict=len(tight),
                            natural=len(ok&natural),**{k:freq[k] for k in ('outside','lane','seen','edge','repeat')})
            winners[m]=ok
        both={m:len(winners[m]&winners['R']) for m in METHODS if m!='R'}
        return dict(scope=scope,methods=methods,both=both),dict(target=target,natural=natural,**winners)


def paired(data,result):
    index=np.array(list(itertools.product(range(3),repeat=6)))+[0,0,0,3,3,3]
    for kind,methods in result['paired'].items():
        def vector(m):
            pairs=[]
            for sn in SCENES['test']:
                for j in 'NBC':
                    q=data[str(sn)][j][kind]
                    g=q['methods'][m]
                    pairs.append([2*g['hit'],q['scope']['missing']+g['pred']])
            sums=np.array(pairs).reshape(6,9,2).sum(1)
            draws=sums[index].sum(1)
            leave=sums.sum(0)-sums
            return draws[:,0]/draws[:,1],leave[:,0]/leave[:,1],draws.shape[0]
        base,left,count=vector('R')
        for m,d in methods.items():
            z,y,_=vector(m)
            need(d['draws']==count and np.allclose(np.percentile(base-z,[2.5,97.5]),d['interval'],atol=1e-12,rtol=0)
                 and np.allclose(left-y,d['leave'],rtol=0,atol=1e-12),'paired checks')


def audit(stage):
    sealed=read(store()/(stage+'-seal.json'))['scenes']
    counts=read(store()/(stage+'-counts.json'))
    result=read(store()/(stage+'-results.json'))
    tallies=Counter()
    ref=Grade()
    recur={k:Counter() for k in ('target','natural',*METHODS,'real_R','real_V')}
    for sn in SCENES[stage]:
        centers,q=alternate_first(inputs(sn))
        for j in VIEWS[stage]:
            with np.load(private_file(stage,sn,j),allow_pickle=False) as stream:
                f={key:stream[key] for key in stream.files}
            need(hash_rows(f)==sealed[str(sn)][j]['arrays'],'raw seal')
            H=camera(SimpleNamespace(x=centers[None]),j)
            need(np.array_equal(centers,f['world']) and np.array_equal(H,f['camera']),'sources')
            tallies['views']+=1
            viewed={}
            for kind in KINDS:
                z=sensor(q,H,sn,kind)
                need(np.allclose(z,f[kind+'_sensor'],atol=1.1e-5,rtol=0),'alternate generator')
                need(np.array_equal(f[kind+'_O'],f[kind+'_sensor'].mean(1)),'direct')
                recalculated,labels=ref.score(f,kind)
                need(recalculated==counts[str(sn)][j][kind],('counts',sn,j,kind))
                tallies['sensors']+=1
                tallies['methods']+=len(METHODS)
                tallies['quads']+=len(z)
                tallies['suggestions']+=sum(r['pred'] for r in recalculated['methods'].values())
                if kind in ('base','bias'):
                    viewed[kind]=labels
            plain=viewed['base']
            other=viewed['bias']
            tallies['changed_targets']+=len(plain['target']^other['target'])
            for m in ('F','R','V'):
                tallies['kept_'+m]+=len(plain[m]&other[m])
            for k,v in plain.items():
                recur[k].update(v)
            for m in ('R','V'):
                recur['real_'+m].update(plain['natural']&plain[m])
        print('recount',stage,sn,flush=True)
    if stage=='test':
        paired(counts,result)
        tallies.update(draws=729,contrasts=8)
    tallies['mismatches']=0
    public={k:{'unique':len(freq),'samples':sum(freq.values()),
               'two_views_or_times':sum(v>=2 for v in freq.values())} for k,freq in recur.items()}
    return {'audit':dict(tallies),'distinct_reference_cells':public}


if __name__=='__main__':
    sys.addaudithook(offline)
    for stage in sys.argv[1:]:
        summary=audit(stage)
        write(store()/(stage+'-audit.json'),summary)
        print(summary,flush=True)
