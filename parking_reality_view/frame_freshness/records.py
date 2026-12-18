from pathlib import Path
import hashlib,json,os,zipfile,sys
import numpy as np,cv2
from fresh import stream,fit,ARMS,METHODS
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
STORE=Path(os.environ.get('FRZ01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingFrameFreshness20261218'));OUT=ROOT/'reports/frame-freshness'
ARCHIVE=Path(os.environ.get('FRZ01_INPUT',Path(os.environ['LOCALAPPDATA'])/'ParkingTemporalOverlap/public/epfl-images.zip'))
DIGEST='10c46701adb4150f469ac74f4f7fde7b858f353cb4e8ee95d103cc0a4410b86a'
def sha(b):return hashlib.sha256(b).hexdigest()
def put(p,a):
    b=(json.dumps(a,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert b==p.read_bytes(),'refuse to replace different frozen data'
    else:p.write_bytes(b)
def read(p):return json.loads(p.read_bytes())
def source_digest():
    with ARCHIVE.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==DIGEST
def record(z,c,first):
    frames=[cv2.imdecode(np.frombuffer(z.read(f'c{c}/{i:08}.jpg'),np.uint8),cv2.IMREAD_COLOR) for i in range(first,first+12)]
    assert all(f.shape==(288,360,3) for f in frames)
    return {a:stream(frames,a) for a in ARMS}
def development():
    cv2.setNumThreads(1);source_digest()
    with zipfile.ZipFile(ARCHIVE) as h:rec=[record(h,0,j) for j in range(1,61,12)]
    d={m:fit(rec,m) for m in 'DR'};d.update(B=dict(threshold=0),S=dict(threshold=0));put(STORE/'train.json',d);print('FIT',d,flush=True)
def evaluate():
    cv2.setNumThreads(1);source_digest();d=read(STORE/'train.json');hs=hashlib.sha256()
    with zipfile.ZipFile(ARCHIVE) as h:
        for c in range(1,6):
            for j in range(63,243,12):
                dst=STORE/'blocks'/f'{c}-{j:03d}.json';a=record(h,c,j);put(dst,a);hs.update(hashlib.sha256(dst.read_bytes()).digest())
            print('camera',c,flush=True)
    # Two distinct physical histories, identical image observations. Source values identify only the *simulated* true history.
    static=np.full((288,360,3),80,np.uint8);seq0=stream([static.copy() for _ in range(12)],'L');seq1=stream([static.copy() for _ in range(12)],'E')
    assert all(seq0[m]==seq1[m] for m in 'BDR') and seq0['S']!=seq1['S']
    seal=dict(input=DIGEST,scores=hs.hexdigest(),training=sha((STORE/'train.json').read_bytes()),identical_static=3,code={n:sha((HERE/n).read_bytes()) for n in ('PROTOCOL_ko.md','fresh.py','records.py')})
    put(STORE/'seal.json',seal);print('SEALED',seal['scores'],flush=True)
if __name__=='__main__':
    if sys.argv[1:] == ['--fit']:development()
    elif sys.argv[1:] == ['--evaluate']:evaluate()
    else:raise SystemExit('specify --fit or --evaluate')
