"""Exploratory: did the fixed bounds exclude the true mapping?
Reads sealed scores. No fitting, search, operational input or rule changes.
"""
from predict_lm import (TEST,MAPS,np,sys,check_scene,load_scene,setup,first_view,
                        REPORT,pins,file,fingerprint,offline,read,write,store,views)
from metric import unsigned_area


def coefficient(q,h):
    q=q[unsigned_area(q)>1e-6]
    center=np.median(q.mean(1),axis=0)
    radius=np.linalg.norm(q-center,axis=2).max()
    denom=h[2,:2]@center+h[2,2]
    if denom<=0 or not np.isfinite(h).all():
        raise ValueError("unexpected map")
    return h[2,:2]*radius/denom


def summarize(rows):
    outside=[n[0]>.55 for n in rows]
    return dict(scenes=len(rows),outside=int(sum(outside)),
                bound=int(sum(n[1]>.55-1e-6 for n in rows)),
                low=float(min(t[0] for t in rows)),high=float(max(t[0] for t in rows)),
                matches=int(sum((t[1]>.55-1e-6)==a for t,a in zip(rows,outside))),
                median_error=float(np.median([t[2] for t in rows])))


def main():
    sys.addaudithook(offline)
    seal=read(REPORT/"test-seal.json")
    if seal["code"]!=pins():
        raise ValueError("revision")
    by={k:{v:[] for v in views(TEST[0])} for k in ("P","C")}
    for i in TEST:
        item=seal["scenes"][str(i)]
        if check_scene(i)!=item["raw"]:
            raise ValueError("source")
        raw=load_scene(i)
        quads=first_view(i,raw)
        for v in views(i):
            lens,marks=setup(raw,quads,i,v)
            with np.load(file(i,v),allow_pickle=False) as record:
                h=record["h"]
                if fingerprint(h,record["tr"],record["y"])!=item["views"][v]["output"]:
                    raise ValueError("prediction")
            g=h[MAPS.index("G")]
            if not np.allclose(g@lens,np.eye(3),rtol=0,atol=1e-9):
                raise ValueError("G")
            for m,j in (("P","base"),("C","clean")):
                a=coefficient(marks[j],g)
                b=coefficient(marks[j],h[MAPS.index(m)])
                if np.max(np.abs(b))>.55000001:
                    raise ValueError("limit")
                by[m][v].append((np.max(np.abs(a)),np.max(np.abs(b)),
                                  np.linalg.norm(a-b)/np.linalg.norm(a)))
        del raw
        print("examined bound",i,flush=True)
    out={k:{v:summarize(r) for v,r in d.items()} for k,d in by.items()}
    write(store()/"limits.json",dict(exploratory=True,conditions=out))
    for k in by:
        print(k,out[k])


if __name__=="__main__":
    main()
