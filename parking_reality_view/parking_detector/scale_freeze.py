"""Freeze supplemental native image predictions and map assignments before any new annotations."""
from settings_local import encode,hashes,read,save,sha,np,checked
from scale_predict import AERIAL,METHODS2,rows,check,store,SCALES,files
from hashlib import sha256
from time import perf_counter
from collections import defaultdict
import freeze

TRIPLE=SCALES/'triple-private.json'
LOCK=SCALES/'scale-lock.json'
SOURCES=('public','site','aerial')
DEPS=(*freeze.MAP_CODE,'scale_predict.py','scale_freeze.py','download_holdout.py','SCALE_ko.md')


def bind():
    freeze.verify()
    stamps={}
    for name in SOURCES:
        group=AERIAL if name=='aerial' else METHODS2
        for m in group:
            s=check(m,name)
            stamps.setdefault(name,{})[m]=sha(store(m,name)[1])
            if name!='aerial':
                h=sha256()
                for meta in read(files(name)[1]):
                    h.update(encode([meta['source'],meta['key'],meta['pixel']]).encode())
                assert h.hexdigest()==s['pixels']
            else:
                assert check('A',name)['pixels']==s['pixels']
            assert s['cost']['n_batches']==dict(public=2789,site=166,aerial=548)[name]
    for m in METHODS2:
        assert len({encode(check(m,n)['spec']) for n in SOURCES})==1
    return dict(primary=sha(freeze.LOCK),code=hashes(*DEPS),inference=stamps)


def verify():
    cur=read(LOCK)
    assert cur['bindings']==bind()
    checked(TRIPLE,cur['maps'])
    return cur


def seal():
    if LOCK.exists():
        verify()
        print('Restored',sha(LOCK))
        return
    key=bind()
    raw,prior,loc,_,graphs,table,dates=freeze.archives()
    assert prior==read(freeze.LOCK)['prior']
    base={c:np.asarray(p).reshape(-1,4) for c,p in loc.items()}
    triples={}
    seconds={}
    for m in METHODS2:
        start=perf_counter()
        active={}
        for meta,r in zip(read(files('public')[1]),rows(m,'public'),strict=True):
            assert (meta['source'],meta['key'],meta['size'])==(r['source'],r['key'],r['size'])
            if r['source']!='cnr':continue
            k=freeze.tick(r['key'])
            assert k[1] in dates and meta['size']==[1000,750]
            a=np.asarray(r['det'][0],float).reshape(-1,6)[:,:4]/[1000,750,1000,750]
            active[k]=[(k[0],i) for i,_ in freeze.observe(a,base[k[0]])]
        assert set(active)=={k for k in raw['full'] if k[1] in dates}
        out=[]
        for record in table:
            cams=tuple(record['cameras'])
            keys=freeze.lookup(record).values()
            nodes=set(v for k in keys for v in active[k])
            assert len(nodes)==sum(len(active[k]) for k in keys)
            graph=freeze.active_groups(nodes,graphs['standard'][cams])
            out.append(dict(active=sorted(nodes),local=len(nodes),graph=graph))
        assert len(out)==4572
        triples[m]=out
        seconds[m]=perf_counter()-start
        print('Applied same map',m,len(out),flush=True)
    lock=dict(bindings=key,maps=save(TRIPLE,triples),map_seconds=seconds)
    print('Sealed',save(LOCK,lock,True))
    verify()


if __name__=='__main__':
    seal()
