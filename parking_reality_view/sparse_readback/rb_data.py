import json,sys,hashlib,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'observation_map'))
from io_public import LAB,SRC,canonical,put,sha,group,inventory
sys.path.insert(0,str(HERE))
STORE=Path(os.environ.get('RBK01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingSparseReadback20261218'))
OUT=ROOT/'reports/sparse-readback'
def selected(rows):
    pools={}
    for i,r in enumerate(rows):
        g='CNR' if r['source']=='cnr' and group(r)!='cam1' else group(r) if r['source'] in ('ndis','pk_camera') else None
        if g:pools.setdefault(g,[]).append((r['pixel'],i))
    ans=sorted(i for v in pools.values() for _,i in sorted(v)[:30]);assert len(ans)==120;return ans
def packet(i):return STORE/'data'/f'{i:04d}.json'
def tim(i):return STORE/'time'/f'{i:04d}.json'
def seal(rows):
    hp=hashlib.sha256();ht=hashlib.sha256()
    for i in selected(rows):
        b=packet(i).read_bytes();t=tim(i).read_bytes();a=json.loads(b);assert a['pixel']==rows[i]['pixel'] and set(a['arms'])==set('FRG')
        assert all(len(a['boxes'])==len(z) for z in a['arms'].values()) and len(json.loads(t))==3
        hp.update(hashlib.sha256(b).digest());ht.update(hashlib.sha256(t).digest())
    return {'pred':hp.hexdigest(),'timing':ht.hexdigest(),'code':{f:sha((HERE/f).read_bytes()) for f in ('PROTOCOL_ko.md','readback_core.py','rb_data.py','infer.py')}}

