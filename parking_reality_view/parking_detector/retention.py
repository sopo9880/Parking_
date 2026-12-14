"""Scoring for the paired resolution audit. All adaptation and direct runs must already be locked."""
from settings_local import STORE,sha,save,read,hashes,np
from collections import Counter,defaultdict
from freeze import records,verify,LOCK
from quality import confirm,ADAPTED,SELECT,files_for
from detector_score import pklot_refs
from scoring import report,audit,rate


def compare():
    verify()
    seals=confirm()
    from annotations import release
    from verify import open_seal
    ndis,_=release(open_seal()[2])
    pk=pklot_refs()
    low=[read(files_for(k)[0]) for k in ADAPTED]
    high=[((r,j) for r,j in records(m,'public') if r['source'] in SELECT) for m in ADAPTED]
    combined=defaultdict(list)
    for damaged,clear in zip(zip(*low,strict=True),zip(*high,strict=True),strict=True):
        meta=clear[0][0]
        assert all(r==meta for r,_ in clear)
        name=meta['source']
        key=meta['key']
        assert len({v['pixel'] for v in damaged})==1
        assert all((v['key'],v['source'])==(key,name) for v in damaged)
        if name=='ndis' and not ndis[key].has_instances:
            continue
        gt=pk[key][-1] if name=='pk_camera' else np.array(ndis[key].boxes).reshape(-1,4)
        for m,small,(_,native) in zip(ADAPTED,damaged,clear,strict=True):
            before=np.array(native['det'][0],float).reshape(-1,6)[:,:4]
            after=np.array(small['det'],float).reshape(-1,6)[:,:4]
            a,orig=audit(before,gt,meta['size'],None)
            b,now=audit(after,gt,meta['size'],orig)
            combined[name,m].append(dict(clean=a,reduced=b))
    results=defaultdict(dict)
    native=read(STORE/'public-result.json')['metrics']
    for (name,m),items in combined.items():
        a=report(items,'clean','clean')
        b=report(items,'reduced','clean')
        assert all(a[t]==native[name][m][t] for t in ['tp','mae','fp','joint'])
        results[name][m]=dict(clean=a,reduced=b,retained=rate(a['tp']-b['lost'],a['tp']),
                             delta_mae=b['mae']-a['mae'],delta_f1=b['f1']-a['f1'])
    info=dict(parent=sha(LOCK),locks=seals,code=hashes('retention.py','scoring.py','quality.py'),
              results=results)
    save(STORE/'quality-result.json',info,True)
    for name,items in results.items():
        print(name,[(m,round(v['retained'],4),round(v['reduced']['f1'],4)) for m,v in items.items()])


if __name__=='__main__':
    compare()
