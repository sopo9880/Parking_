from pathlib import Path
import sys,os,hashlib,json
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path.insert(0,str(ROOT/'vehicle_masks'))
from bridge import OUT as PRIOR,packet,seal
from data import LAB,load
from geometry import blob
from point import lower,boxpt
ST=Path(os.environ.get('LCP01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingLowerPoint20261218'));OUT=ROOT/'reports/lower-contour-point'
LOCK='d75f37a548de82346601fdb8bb4bb7b335be39d2f91237735147b5d73535e306'
def sha(b):return hashlib.sha256(b).hexdigest()
def put(f,v):
    f.parent.mkdir(exist_ok=True,parents=True);a=f.with_suffix('.tmp');a.write_bytes((json.dumps(v,sort_keys=True,separators=(',',':'))+'\n').encode());os.replace(a,f)
def main():
 rows=load(PRIOR/'images.json');lock=(PRIOR/'bridge-lock.json').read_bytes();assert sha(lock)==LOCK and seal(rows)==json.loads(lock) and len(rows)==512
 sel=[ds*256+4*j+2 for ds in range(2) for j in range(64)];code={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','observe.py','point.py')};results=[]
 for i in sel:
    a=rows[i];v=load(packet(i))['result'];s={'B':[boxpt(b) for b in v['boxes']]}
    for m in 'HE':
        s[m]=[]
        for item in v[m]:
            bb=blob(item,(720,1280));s[m].append(lower(bb.p,bb.x,bb.y))
    assert all(len(t)==len(v['boxes']) for t in s.values());results.append(dict(pixel=a['pixel'],source=a['source'],key=a['key'],boxes=v['boxes'],points=s))
 put(ST/'points.json',results);put(ST/'seal.json',dict(records=sha((ST/'points.json').read_bytes()),code=code,prior=LOCK,n=len(results)));print('Frozen point estimates: 128 pictures / archived 512 packets, no new detector calls')
if __name__=='__main__':main()
