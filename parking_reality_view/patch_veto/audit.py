"""Independent standard-library recomputation. --local reopens frozen predictions/labels; --bundle needs no field data."""
import argparse,csv,hashlib,json,math,sys
from collections import Counter
from zipfile import ZipFile
from utils import *
ARMS=('B','D','H','M','P')
def overlap(a,b):
    area=lambda z:max(0,z[2]-z[0])*max(0,z[3]-z[1])
    c=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return c/max(1e-10,area(a)+area(b)-c)
def maximum(b,g):
    links=[[i for i,t in enumerate(g) if overlap(s,t)>=.50] for s in b];owners={}
    def augment(p,seen):
        for t in links[p]:
            if t in seen:continue
            seen.add(t)
            if t not in owners or augment(owners[t],seen):
                owners[t]=p;return True
        return False
    return sum(augment(p,set()) for p in range(len(b)))
def geometry(a,b):
    old=[(0,i) for i in range(len(a))];new=[(1,i) for i in range(len(b))]
    parent={x:x for x in old+new}
    def root(x):
        while x!=parent[x]:x=parent[x]
        return x
    for o in old:
        for n in new:
            if overlap(a[o[1]],b[n[1]])>=.2:parent[root(n)]=root(o)
    counts={}
    for x in old+new:counts.setdefault(root(x),[0,0])[x[0]]+=1
    kinds=set()
    for n,m in counts.values():
        if n!=m:kinds.add('isolated' if n*m==0 else 'split' if n==1 else 'merge' if m==1 else 'many')
    assert kinds
    return next(iter(kinds)) if len(kinds)==1 else 'mixed'
def scalar(pred,y):
    keys='n abs_error equal below above changed stable delta_hit direction_hit false_change'.split()
    out=dict.fromkeys(keys,0)
    for i,(v,t) in enumerate(zip(pred,y,strict=True)):
        out['n']+=1;out['abs_error']+=abs(v-t);out['equal']+=v==t;out['above']+=v>t;out['below']+=v<t
        if not i:continue
        dp=v-pred[i-1];dt=t-y[i-1]
        if dt:
            out['changed']+=1;out['delta_hit']+=dp==dt;out['direction_hit']+=dp*dt>0
        else:out['stable']+=1;out['false_change']+=dp!=0
    return out
def tri(pred,ys):
    v=dict.fromkeys('n joint sum_equal cancellation trans stable changed change_hit false_change'.split(),0)
    for i,(r,t) in enumerate(zip(pred,ys,strict=True)):
        eq=r==t;eqsum=sum(r)==sum(t);v['n']+=1;v['joint']+=eq;v['sum_equal']+=eqsum;v['cancellation']+=eqsum and not eq
        if not i:continue
        v['trans']+=1;a=[u-vv for u,vv in zip(r,pred[i-1])];b=[u-vv for u,vv in zip(t,ys[i-1])]
        if any(b):v['changed']+=1;v['change_hit']+=a==b
        else:v['stable']+=1;v['false_change']+=any(a)
    return v
def local():
    z=read(OUT/'aggregate.json');rs=getpred()
    assert z['seal']==sha(LAB/'predictions.json');seal=read(LAB/'seal.json')
    assert all(sha(HERE/p)==h for p,h in seal['sources'].items())
    truth=read(checked(STORE/'field-counts-private.json','1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1'))['truth']
    by={(r['group'],r['t']):r for r in rs['site']}
    times=sorted({k for g,k in by});assert len(by)==372 and times==list(range(0,2461,20))
    D=[[len(by[j,t]['D']) for j in range(3)] for t in times]
    for arm in ARMS:
        x=[[len(by[j,t][arm]) for j in range(3)] for t in times]
        for start,n in [(0,'full'),(30,'late')]:
            p=x[start:];y=truth[start:];panel=[scalar([r[j] for r in p],[r[j] for r in y]) for j in range(3)]
            s=z['site'][n][arm];assert s['panels']==panel and s['total']=={k:sum(row[k] for row in panel) for k in panel[0]} and s['triple']==tri(p,y)
        s=dict.fromkeys(['saved','introduced','lost_true_D','new_true'],0)
        for i in range(1,len(times)):
            for j in range(3):
                actual=truth[i][j]-truth[i-1][j];a=x[i][j]-x[i-1][j];d=D[i][j]-D[i-1][j]
                if actual:
                    s['lost_true_D']+=d==actual and a!=actual;s['new_true']+=d!=actual and a==actual
                elif i>30 and j:
                    s['saved']+=d!=0 and a==0;s['introduced']+=d==0 and a!=0
        assert s==z['cross'][arm]
    focus=[Counter(),Counter(),Counter()]
    for i in range(31,124):
        for j in (1,2):
            r=by[j,times[i]];s=by[j,times[i-1]];d=len(r['D'])-len(s['D'])
            if not d or truth[i][j]!=truth[i-1][j]:continue
            rf=(r['F']-s['F'])*d;f='same' if rf>0 else 'flat' if rf==0 else 'opposite'
            tags=[t[1] for t in r['tag'] if (t[0]=='new')==(d>0)]
            cat='invalid' if 'invalid' in tags else 'all_changed' if all(t=='changed' for t in tags) else 'some_changed' if any(t=='changed' for t in tags) else 'none_changed'
            kind=geometry(s['D'],r['D']);out='removed' if len(r['P'])==len(s['P']) else 'remains'
            for ctr,k in zip(focus,[f'{j}:{f}:{cat}',f'{j}:{kind}:{cat}',f'{j}:{cat}:{out}']):ctr[k]+=1
    assert [dict(c) for c in focus]==[z['focus'][k] for k in ('panel_rf_patch','panel_geometry_patch','panel_patch_outcome')]
    with ZipFile(checked(HOME/'ParkingTemporalOverlap/public/multiclass_ground_truth.zip','3cf3ebe9c40762f69071110dffd8b63102fa7ba4254730af3ef66be45c45021d')) as ar:
        names=set(ar.namelist());hist={s:{a:Counter() for a in ARMS} for s in ['all','annotation_only']}
        for r in rs['epfl']:
            cam,t=map(int,r['key'].split('/'));key=f'bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame{t:04d}_cam{cam}.txt'
            # Some versions use unpadded frame numbers; read official numeric fields.
            if key not in names:
                key=next((n for n in names if n.startswith('bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame') and n.endswith('.txt') and tuple(map(int,n.rsplit('det_frame',1)[1][:-4].split('_cam')))==(t,cam)),None)
            g=[] if key is None else [list(map(float,l.split())) for l in ar.read(key).splitlines() if l.strip()]
            for a in ARMS:
                b=r[a];m=maximum(b,g)
                for sc in (('all',) if key is None else ('all','annotation_only')):hist[sc][a][len(b),len(g),m]+=1
    data=[]
    for sc,hh in hist.items():
        for a,dist in hh.items():
            c=Counter()
            for (k,n,m),f in sorted(dist.items()):
                data.append(dict(sample=sc,arm=a,pred=k,ref=n,matched=m,images=f))
                for name,v in dict(n=1,truth=n,pred=k,tp=m,fp=k-m,fn=n-m,equal=int(k==n),joint=int(k==n==m),abs_error=abs(k-n)).items():c[name]+=v*f
            assert dict(c)==z['public'][sc][a]
    with (OUT/'public_histogram.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n');w.writeheader();w.writerows(data)
    print('Independent field metrics, field diagnostic strata, EPFL augmenting-path matches match for all 5 arms.')
def bundle(hashes=True):
    z=read(OUT/'aggregate.json')
    for arm in ARMS:
        for scope in ['full','late']:
            s=z['site'][scope][arm];t=s['total'];tr=s['triple'];assert all(sum(row[k] for row in s['panels'])==v for k,v in t.items())
            assert tr['joint']+tr['cancellation']==tr['sum_equal'] and t['n']==t['equal']+t['above']+t['below']
        c=z['cross'][arm];s=z['site']['late'][arm];assert 84-c['saved']+c['introduced']==sum(row['false_change'] for row in s['panels'][1:])
        assert 15-c['lost_true_D']+c['new_true']==z['site']['full'][arm]['total']['delta_hit']
    assert all(sum(v.values())==84 for v in z['focus'].values())
    tab=list(csv.DictReader((OUT/'public_histogram.csv').open(encoding='utf8')))
    for sc,methods in z['public'].items():
        for a,s in methods.items():
            lines=[(int(r['pred']),int(r['ref']),int(r['matched']),int(r['images'])) for r in tab if (r['sample'],r['arm'])==(sc,a)]
            derived=[sum(fn(p,g,m)*f for p,g,m,f in lines) for fn in [lambda p,g,m:1,lambda p,g,m:g,lambda p,g,m:p,lambda p,g,m:m,lambda p,g,m:p-m,lambda p,g,m:g-m,lambda p,g,m:p==g,lambda p,g,m:p==g==m,lambda p,g,m:abs(p-g)]]
            assert derived==[s[k] for k in ('n','truth','pred','tp','fp','fn','equal','joint','abs_error')]
    if hashes:
        pg=HERE.parents[1];ls=(OUT/'sha256sums.txt').read_text().splitlines()
        actual={p.relative_to(pg).as_posix() for root in (HERE,OUT) for p in root.iterdir() if p.is_file() and p!=OUT/'sha256sums.txt'}
        printed=set()
        for l in ls:
            h,n=l.split('  ',1);assert n in actual and n not in printed;checked(pg/n,h);printed.add(n)
        assert actual==printed
        print('Verified hashes',len(ls))
    print('Offline aggregate checks passed.')
if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--local',action='store_true');g.add_argument('--bundle',action='store_true');a=p.parse_args()
    if a.local:local();bundle(False)
    else:bundle()
