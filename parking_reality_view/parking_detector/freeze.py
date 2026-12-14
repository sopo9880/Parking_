"""Join native CNR observations to the fixed, previously learned map. No target annotations."""
from settings_local import BASE,STORE,save,read,checked,sha,hashes,np
from head_control import PANEL as METHODS,verify_head
from quality import confirm
from direct import restore,paths,SOURCES
from capture import files
from time import perf_counter
import sys
import json

sys.path.insert(1,str(BASE/'position_preservation'))
from project import parent_detector
from decisions import archives,lookup,tick
from parking_infer import observe
from witness import active_groups

BUNDLE=STORE/'triple-inputs-private.json'
LOCK=STORE/'observations-seal.json'
MAP_CODE=['freeze.py','TRANSFER_ko.md','../view_witness/predict.py','../view_witness/witness.py',
          '../clock_geometry/parking_infer.py','../clock_geometry/parking_groups.py']


def records(m,name):
    assert name in SOURCES and m in METHODS
    file,stamp=paths(m,name)
    restore(m,name)
    expected=read(files(name)[1])
    with file.open(encoding='utf8') as f:
        for meta,line in zip(expected,f,strict=True):
            row=json.loads(line)
            assert (meta['source'],meta['key'])==(row['source'],row['key'])
            assert len(row['det'])==(3 if name=='site' else 1)
            yield meta,row


def receipt():
    return {m:{s:sha(paths(m,s)[1]) for s in SOURCES} for m in METHODS}


def verify():
    verify_head()
    lock=read(LOCK)
    assert lock["low_resolution"]==confirm()
    for m in METHODS:
        for source in SOURCES:
            restore(m,source)
    assert lock['direct']==receipt() and lock['map_code']==hashes(*MAP_CODE)
    assert lock['triple']==sha(BUNDLE)
    for name in SOURCES:
        _,manifest,old,stamp=files(name)
        assert read(stamp)['manifest']==sha(manifest) and read(stamp)['archive']==sha(old)
    return lock


def freeze():
    if LOCK.exists():
        print('Already frozen',verify()['triple'])
        return
    for method in METHODS:
        for source in SOURCES:
            restore(method,source)
    verify_head()
    quality=confirm()
    parent_detector()
    raw,prior,loc,_,graphs,table,dates=archives()
    views={c:np.asarray(p).reshape(-1,4) for c,p in loc.items()}
    out={}
    info={}
    for m in METHODS:
        t=perf_counter()
        active={}
        for meta,r in records(m,'public'):
            if r['source']!='cnr':
                continue
            key=tick(r['key'])
            assert key[1] in dates and meta['size']==[1000,750]
            boxes=np.asarray(r['det'][0],float).reshape(-1,6)[:,:4]/[1000,750,1000,750]
            c=key[0]
            active[key]=[(c,i) for i,_ in observe(boxes,views[c])]
        assert set(active)=={k for k in raw['full'] if k[1] in dates}
        rows=[]
        for record in table:
            cameras=tuple(record['cameras'])
            nodes=set(node for key in lookup(record).values() for node in active[key])
            if len(nodes)!=sum(len(active[key]) for key in lookup(record).values()):
                raise ValueError('Invalid graph vertex')
            graph=active_groups(nodes,graphs['standard'][cameras])
            rows.append(dict(active=sorted(nodes),local=len(nodes),graph=graph))
        out[m]=rows
        info[m]=dict(photos=len(active),triples=len(rows),elapsed_seconds=perf_counter()-t)
        print('Applied fixed map',m,info[m],flush=True)
    lock=dict(low_resolution=quality,direct=receipt(),prior=prior,map_code=hashes(*MAP_CODE),summary=info,
              triple=save(BUNDLE,out))
    print('Sealed main, diagnostic and map outputs',save(LOCK,lock,True))
    verify()


if __name__=='__main__':
    freeze()
