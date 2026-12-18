"""Freeze decisions without reading coordinates. Only hashes leave the machine."""
import argparse
from snap import replay,MODES
from data import *
def arrays(sn,r):
    ev,truth=traffic(sn,r)
    out=np.full((N-10,4,3,2),-1,dtype=np.int32)
    for t,row in replay(ev,N):
        for j,m in enumerate(MODES):
            if row[m] is not None:out[t-10,j]=row[m]
    return out
def run(stage):
    private().mkdir(parents=True,exist_ok=True)
    records={}
    for sn in STAGES[stage]:
        rows={}
        for r in REGIMES:
            a=arrays(sn,r);rows[r]=h(a.tobytes());p=private()/f'sc-{sn}-{r}.npy'
            if p.exists():assert np.array_equal(np.load(p),a)
            else:np.save(p,a)
        records[str(sn)]=rows
    doc=dict(scenes=records,code={n:h((HERE/n).read_bytes().replace(b'\r\n',b'\n')) for n in ('snap.py','data.py','seal.py','score.py','audit.py','PROTOCOL_ko.md')})
    dest=OUT/f'{stage}-seal.json'
    if dest.exists():assert read(dest)==doc
    else:dump(dest,doc)
if __name__=='__main__':
    for s in sys.argv[1:]:run(s)
