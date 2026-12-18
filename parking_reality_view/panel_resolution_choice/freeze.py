from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent
ST=Path(os.environ.get('PRC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingPanelChoice20261218'));OUT=ROOT/'reports/panel-resolution-choice'
BASE=Path(os.environ['LOCALAPPDATA']);CTR=BASE/'ParkingContrastTransfer20261218';MRC=BASE/'ParkingMirrorCompute20261218';SST=BASE/'ParkingScreenScaleTransfer20261218'
sys.path.insert(0,str(ROOT/'vehicle_masks'))
from data import LAB,load,source
from registry import packets,open_packet
from route import choose,bundles
def sha(x):return hashlib.sha256(x).hexdigest()
def put(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);f=p.with_suffix('.tmp');f.write_bytes((json.dumps(v,sort_keys=True,separators=(',',':'))+'\n').encode());os.replace(f,p)
def arrangements(rows):
 g=sorted([i for i,r in enumerate(rows) if r['tick'] is not None and r['tick']>=3000],key=lambda i:rows[i]['tick']);u=sorted([i for i,r in enumerate(rows) if r['review_key']],key=lambda i:rows[i]['pts']);assert len(g)==94 and len(u)==42 and not set(g)&set(u);return [g,u]
def main():
 _,rows=source('site');se=load(LAB/'lock.json')['site'];h=hashlib.sha256()
 for i,j,row,p in packets(rows,'site'):h.update(bytes.fromhex(sha(p.read_bytes())))
 assert h.hexdigest()==se['rows'] and se['n']==498;out={}
 for name,ii in zip(('field','review'),arrangements(rows)):
    zr=[]
    for t,i in enumerate(ii):
        r=rows[i];boxes=[open_packet(i,j,r,LAB/'site'/f'{i:04d}-{j}.json')['boxes']['Y'] for j in range(3)];zr.append(choose(boxes,[(864,486)]*3,t))
    out[name]=zr
 cr=(CTR/'seal.json').read_bytes();assert sha(cr)=='9a8d0446ad503078640b7ab5e65ce94b19fc72c39cf4d73db9be77c48dc27aff';s=json.loads(cr);out['public']=[]
 for t,seq in enumerate(bundles()):
    z=[]
    for ds,j in seq:
        r=(CTR/ds/(str(j)+'.json')).read_bytes();assert sha(r)==s['packets'][ds][j];z.append(json.loads(r)['box']['O'])
    out['public'].append(choose(z,[(1280,720)]*3,t))
 put(ST/'routes.json',out);put(ST/'seal.json',dict(routes=sha((ST/'routes.json').read_bytes()),code={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','freeze.py','route.py')}));print('Frozen decisions: field 94 + 42, public 64; no premium outcomes or labels used')
if __name__=='__main__':main()
