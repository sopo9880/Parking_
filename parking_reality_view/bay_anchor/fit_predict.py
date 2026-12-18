"""Supervise only on the UFPR05 source. Test cameras receive just frozen H model observations."""
from anchor_data import *
from geom_anchor import train,positions
from fingerprints import add
def validate():
    dig={'H':hashlib.sha256()}
    for i,r in enumerate(inventory()):
        p=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert p['index']==i and p['pixel']==r['pixel'];add(dig,p['out'],bytes.fromhex(r['pixel']))
    h=json.loads((ROOT/'reports/vehicle-masks/public-fingerprints.json').read_bytes())['methods']['H'];assert h==dig['H'].hexdigest()
    from bridge import seal as bseal
    z=json.loads((LAB/'bridge/images.json').read_bytes());a=bseal(z);assert a==json.loads((LAB/'bridge/bridge-lock.json').read_bytes())
    return h,a['rows']
def run():
    src=validate();g=groups();r=g['ufpr05'];car,csha=data_for('ufpr05',r,'cars');sp,ssha=data_for('ufpr05',r,'spots');X=[];Y=[];m=Counter()
    for row in r:
        key=row[2]
        if key not in car or key not in sp:m['missing_frame']+=1;continue
        b,f=cached(row);ok,_,mm=reference(car[key],sp[key],b);m.update(mm)
        for i,j,c,area in ok:
            X.append(f[i]);Y.append((c-b[i,:2])/(b[i,2:]-b[i,:2]))
    assert len(X)==m['matched'] and len(X)>50
    fit=train(X,Y);fitraw=canonical(fit);put(STORE/'local_fit.json',fitraw)
    for name,rs in sorted(g.items()):
        if name=='ufpr05':continue
        for k,row in enumerate(rs):
            b,f=cached(row);pts=[positions(box,ff,fit) for box,ff in zip(b,f,strict=True)]
            put(packet(name,k),canonical(dict(pixel=row[0],xy={arm:[d[arm].tolist() for d in pts] for arm in 'CFKM'})))
    freeze=dict(model_sha=sha(fitraw),predictions=seal(g),training=dict(m),sources=list(src),train_labels=[csha,ssha],
                code={n:sha((HERE/n).read_bytes()) for n in ('PROTOCOL_ko.md','geom_anchor.py','anchor_data.py','fit_predict.py')})
    put(STORE/'seal.json',canonical(freeze));print('SEALED',freeze['model_sha'],freeze['predictions'],dict(m))
if __name__=='__main__':run()

