from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path.insert(0,str(ROOT/'midframe_witness'));from io_study import split,put,sha,canonical
from io_public import LAB,add
OUT=ROOT/'reports/grid-change-flow';STORE=Path(os.environ.get('GCF01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingGridChangeFlow20261218'))
def run():
 rows,gp,_=split();uses={i for blocks in gp.values() for block in blocks for i in block};sig={k:hashlib.sha256() for k in ('Y','C','H')};pack={}
 for i,r in enumerate(rows):
    z=json.loads((LAB/'public'/f'{i:04d}-0.json').read_bytes());assert (z['pixel'],z['index'],z['part'])==(r['pixel'],i,0);add(sig,z['out'],bytes.fromhex(r['pixel']))
    if i in uses:
        points=[[(x+u)/2,(y+v)/2] for x,y,u,v in z['out']['boxes']['H']];pack[str(i)]=dict(pixel=r['pixel'],wh=r['size'],pts=points)
 expected=json.loads((ROOT/'reports/vehicle-masks/public-fingerprints.json').read_bytes())['methods'];assert all(x.hexdigest()==expected[k] for k,x in sig.items());file=STORE/'pack.json';put(file,canonical(pack));put(STORE/'seal.json',canonical(dict(packet=sha(file.read_bytes()),code={n:sha((P/n).read_bytes()) for n in ('grid_flow.py','observe.py','PROTOCOL_ko.md')},model_output=expected['H'])));print('verified full detector output; selected frames',len(pack),flush=True)
if __name__=='__main__':run()

