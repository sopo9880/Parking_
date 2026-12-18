from pathlib import Path
import sys,os,io,struct,urllib.request,zlib,time,json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from PIL import Image
from core import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/inner-outer-gallery';S=Path(os.environ['LOCALAPPDATA'])/'ParkingInnerOuterGallery01';sys.path.append(str(P.parent/'gallery_separation_audit'))
from run_gsa_import import read,URL,TOTAL,F
def hs(b):return sha256(b).hexdigest()
def wr(p,v):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(v,sort_keys=True,separators=(',',':'))+'\n').encode())
def rd(p):return json.loads(p.read_bytes())
def code():return {n:hs((P/n).read_bytes())for n in ('core.py','run.py','run_gsa_import.py','protocol.md')}
def get(z):
 start=TOTAL-F.stat().st_size+z.header_offset;length=30+len(z.filename.encode())+256+z.compress_size;assert length<201000
 headers={'Range':f'bytes={start}-{start+length-1}','Accept-Encoding':'identity'}
 for attempt in range(3):
  try:
   with urllib.request.urlopen(urllib.request.Request(URL,headers=headers),timeout=40)as a:
    assert a.status==206 and a.headers['Content-Range']==f'bytes {start}-{start+length-1}/{TOTAL}';b=a.read(length+1);assert len(b)==length
   n,e=struct.unpack_from('<HH',b,26);j=30+n+e;assert b[:4]==b'PK\x03\x04'and b[30:30+n].decode()==z.filename;raw=zlib.decompress(b[j:j+z.compress_size],-15);assert len(raw)==z.file_size and zlib.crc32(raw)==z.CRC
   with Image.open(io.BytesIO(raw))as f:im=np.array(f.convert('RGB').resize((48,32),Image.Resampling.BILINEAR))
   return im,hs(raw),length
  except (OSError,TimeoutError):
   if attempt==2:raise
   time.sleep(2**attempt)
def freeze():
 import torch,torchvision
 from torchvision.models import resnet18
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);weight=Path.home()/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth';wh=hs(weight.read_bytes());assert wh=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
 model=resnet18(weights=None);model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True));model.fc=torch.nn.Identity();model.eval()
 rows=sample(read());assert sum(v[-1].compress_size+512 for _,v in rows)<48_000_000
 with ThreadPoolExecutor(max_workers=3)as pool:raw=list(pool.map(lambda sv:get(sv[1][-1]),rows))
 assert len(set(x[1]for x in raw))==len(rows)
 features={k:[]for k in 'AFIO'}
 with torch.inference_mode():
  for s in range(0,len(raw),8):
   variants_rgb=[variants(rr[0])for rr in raw[s:s+8]];features['A']+= [v[1]for v in variants_rgb]
   images=np.concatenate([np.stack([np.asarray(Image.fromarray(u).resize((224,224),Image.Resampling.BILINEAR))for u in v[0]])for v in variants_rgb])
   x=torch.from_numpy(images).permute(0,3,1,2).float()/255;x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
   emb=model(x).numpy().astype('float64');emb/=np.linalg.norm(emb,axis=1)[:,None]
   for j,k in enumerate('FIO'):features[k]+=list(emb[j::3])
 S.mkdir(parents=True,exist_ok=True);np.savez(S/'features.npz',**{k:np.asarray(a)for k,a in features.items()});lab=[[s,v[1],v[5]]for s,v in rows];wr(S/'roles.json',lab);counts={s:sum(1 for v in lab if v[0]==s)for s in('Q','G')};wr(O/'seal.json',dict(code=code(),source=hs(F.read_bytes()),weights=wh,features=hs((S/'features.npz').read_bytes()),roles=hs((S/'roles.json').read_bytes()),selected_sha_set=hs(''.join(sorted(a[1]for a in raw)).encode()),photos=counts,bytes=sum(a[2]for a in raw),versions=[str(torch.__version__),str(torchvision.__version__)]))
 print('FROZEN',counts,flush=True)
def score():
 s=rd(O/'seal.json');assert s['features']==hs((S/'features.npz').read_bytes()) and s['roles']==hs((S/'roles.json').read_bytes()) and s['code']==code();lab=rd(S/'roles.json');f=np.load(S/'features.npz');out=[];independent=[]
 for j,(role,c,g)in enumerate(lab):
  if role!='Q':continue
  for k in range(1,5):
   if c==k:continue
   ix=[i for i,(role2,cam,_)in enumerate(lab)if role2=='G'and cam==k];ok=[lab[i][2]==g for i in ix];ans={}
   for arm in 'AFIO':
    r=predict(f[arm][j],f[arm][ix],arm);v=f[arm][j];scores=[-float(np.linalg.norm(f[arm][i]-v))if arm=='A'else float(np.einsum('i,i->',v,f[arm][i]))for i in ix];alt=sorted(range(len(ix)),key=lambda z:(-scores[z],z))[:5];assert r==alt
    ans[arm]=[len(ix),int(bool(r)and ok[r[0]]),int(any(ok[a]for a in r))]
   out.append([c,k,any(ok),ans])
 summary=summarize(out);wr(S/'decisions.json',out);wr(O/'summary.json',summary);print(summary)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

