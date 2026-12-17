"""Post-freeze, pre-scoring descriptive checks. No refitting and no decision rules."""
from collections import Counter
from predict_lm import (TEST,MAPS,np,sys,check_scene,load_scene,stream,camera,read,write,store,
                        REPORT,pins,file,fingerprint,offline)
from decision import MAIN,ratio
from scene_lm import project
from audit_lm import require,displacement,transform

CHOICES=("P","A","S","G","B","H","E","L")


def selected(raw,t,c):
    """Dictionary lookup restricted to novel cars and eligible clock ticks."""
    fresh=np.flatnonzero(~np.isfinite(raw.x[0,:,0]))
    use=(t>=50)&(t%10==0)&np.isin(c,fresh)
    index={(int(c[j]),int(t[j])):j for j in np.flatnonzero(use)}
    require(len(index)==use.sum(),"ambiguous endpoint")
    times=np.arange(50,len(raw.x)-10,10)
    starts=raw.x[times][:,fresh]
    ends=raw.x[times+10][:,fresh]
    members,slots=np.nonzero((np.hypot(*(ends-starts).transpose(2,0,1))>=1).T)
    vehicles=fresh[members]
    who=set(vehicles)
    start=times[slots]
    a=np.array([index.get((k,h),-1) for k,h in zip(vehicles,start)],dtype=int)
    b=np.array([index.get((k,h+10),-1) for k,h in zip(vehicles,start)],dtype=int)
    valid=(a>=0)&(b>=0)
    a,b=a[valid],b[valid]
    x=raw.x[t[a],c[a]]
    y=raw.x[t[b],c[b]]
    d=displacement(x,y)
    return a,b,x,y,d,c[a],dict(before=len(who),tracks=len(set(c[a])),
                               opportunities=len(vehicles),eligible=len(d))


def estimate(i,v,raw,pin,counts):
    t,p,c=stream(raw,i,v)
    with np.load(file(i,v),allow_pickle=False) as data:
        h=data["h"]
        require(pin["output"]==fingerprint(h,data["tr"],data["y"]),"changed predictions")
    a,b,x,y,d,who,scope=selected(raw,t,c)
    require(all(scope[k]==counts["scope"][k] for k in ("eligible","tracks","opportunities")),"scope")
    lens=camera(raw,v)
    clean_x=project(lens,x)
    clean_y=project(lens,y)
    result={}
    table={}
    for m in CHOICES:
        H=h[MAPS.index(m)]
        observed=displacement(transform(H,p[a]),transform(H,p[b]))
        control=displacement(transform(H,clean_x),transform(H,clean_y))
        hit=np.abs(observed-d)<=.2*d
        exact=np.abs(control-d)<=.2*d
        table[m]=hit
        if m=="G":
            require(np.allclose(control,d,atol=1e-7,rtol=0),"geometry control")
        result[m]={}
        for name,sel in {"new":d>=1,"near":d<3,"medium":(d>=3)&(d<10),"far":d>=10}.items():
            n=counts["distances"][m][name]
            require(sel.sum()==n["n"] and (sel&hit).sum()==n["hit"],"re-join")
            def count(ok):
                return int((sel&ok).sum())
            item=dict(n=int(sel.sum()),hit=count(hit),low=count((observed-d)<-.2*d),
                      high=count((observed-d)>.2*d),unavailable=count(~np.isfinite(observed)),
                      exact=count(exact),recovered=count(exact&~hit),lost=count(hit&~exact))
            require(item["hit"]+item["low"]+item["high"]+item["unavailable"]==item["n"],"tails")
            result[m][name]=item
    return scope,who,table,result


def main():
    sys.addaudithook(offline)
    seal=read(REPORT/"test-seal.json")
    require(seal["code"]==pins(),"changed check")
    counts=read(store()/"test-counts.json")
    scene={}
    sums={m:{g:Counter() for g in ("new","near","medium","far")} for m in CHOICES}
    joint=Counter()
    for i in TEST:
        pin=seal["scenes"][str(i)]
        require(check_scene(i)==pin["raw"],"source")
        raw=load_scene(i)
        tables=[]
        for v in MAIN:
            part,k,table,r=estimate(i,v,raw,pin["views"][v],counts[str(i)][v])
            if tables:
                require(np.array_equal(k,who) and part==scope,"same windows")
            scope,who=part,k
            for m in CHOICES:
                for g,row in r[m].items():
                    sums[m][g].update(row)
            tables.append(table)
            p,a=table["P"],table["A"]
            joint.update(dict(both=int((p&a).sum()),P=int((p&~a).sum()),
                              A=int((~p&a).sum()),neither=int((~p&~a).sum())))
        sizes=Counter(who)
        macro={}
        for m in CHOICES:
            total=sum((table[m].astype(int) for table in tables))
            macro[m]=sum(float(total[who==k].sum())/(len(MAIN)*n) for k,n in sizes.items())
        scene[str(i)]=dict(scope=scope,macro_sum=macro)
        print("diagnostics",i,scope,flush=True)
    total=sum(x["scope"]["tracks"] for x in scene.values())
    averages={m:ratio(sum(s["macro_sum"][m] for s in scene.values()),total) for m in CHOICES}
    out=dict(supplement=True,scenes=scene,macro=averages,counts=sums,joint=joint)
    write(store()/"sensitivity.json",out)
    print(averages,dict(joint))


if __name__=="__main__":
    main()
