from pathlib import Path,PurePosixPath
import os,sys,hashlib,json,struct,io,zlib,zipfile,urllib.request,time
from collections import defaultdict
from vectors import *
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/coarse-embedding-transfer';ST=Path(os.environ['LOCALAPPDATA'])/'ParkingCoarseEmbeddingTransfer01';PR=ST.parent/'ParkingCrossviewColourSignature01';INDEX=ST.parent/'ParkingClockGeometry/public-rhd/index';URL='https://researchdata.bath.ac.uk/1574/1/RoundaboutHD.zip';TOTAL=8075314494;WT=Path.home()/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth';WP='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
def hs(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,d):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(d,sort_keys=True,indent=1)+'\n').encode())
def code():return {f:hs((P/f).read_bytes())for f in ('run.py','vectors.py','protocol.md')}
def prep():
 import torch,torchvision
 from torchvision.models import resnet18
 old=rd(R/'reports/crossview-colour-signature/seal.json');desc=rd(PR/'source.json');assert old['crop_selection_hash']==hs((PR/'features.json').read_bytes())and hs(INDEX.read_bytes())==old['index']and hs(WT.read_bytes())==WP
 meta=rd(PR/'features.json');want={k:(c,p)for g,c,k,p,a in meta}
 begin,end=desc['range'];assert 0<end-begin<40_000_000;req=urllib.request.Request(URL,headers={'Range':f'bytes={begin}-{end-1}','Accept-Encoding':'identity'})
 with urllib.request.urlopen(req,timeout=90) as f:
  assert f.status==206 and f.headers['Content-Range']==f'bytes {begin}-{end-1}/{TOTAL}';buf=f.read(end-begin+1);assert len(buf)==end-begin
 ib=INDEX.read_bytes();zf=zipfile.ZipFile(io.BytesIO(ib));mem={};s=hashlib.sha256()
 for v in zf.infolist():
  if '/query_images/'not in v.filename or not v.filename.endswith('.jpg'):continue
  j=v.header_offset+TOTAL-len(ib)-begin;n,e=struct.unpack_from('<HH',buf,j+26);assert buf[j:j+4]==b'PK\x03\x04' and buf[j+30:j+30+n].decode()==v.filename;at=j+30+n+e;raw=zlib.decompress(buf[at:at+v.compress_size],-15);assert len(raw)==v.file_size and zlib.crc32(raw)==v.CRC;k=hs(raw);s.update(bytes.fromhex(k))
  if k in want:
   with Image.open(io.BytesIO(raw))as im:pair=small(im)
   assert np.array_equal(np.asarray(pair[0]).reshape(48,3),want[k][1]);mem[k]=pair
 assert s.hexdigest()==old['decoded_digest'] and set(want)==set(mem);del buf;keys=sorted(mem)
 torch.set_num_threads(2);torch.manual_seed(113);net=resnet18(weights=None);net.load_state_dict(torch.load(WT,map_location='cpu',weights_only=True));net.fc=torch.nn.Identity();net.eval()
 xx={'A':np.array([np.asarray(mem[k][0],float).mean((0,1))/255 for k in keys])};mean=torch.tensor([.485,.456,.406]).reshape(1,3,1,1);sd=torch.tensor([.229,.224,.225]).reshape(1,3,1,1);tim={}
 with torch.inference_mode():
  for a in 'LGC':
   vec=[];t=time.perf_counter()
   for j in range(0,len(keys),16):
    inp=np.stack([view(mem[k],a) for k in keys[j:j+16]]);x=torch.from_numpy(inp).permute(0,3,1,2).float()/255;vec.append(net((x-mean)/sd).numpy())
   xx[a]=unit(np.vstack(vec).astype(float));tim[a]=time.perf_counter()-t
 ST.mkdir(exist_ok=True);np.savez_compressed(ST/'vectors.npz',keys=keys,**xx);wr(ST/'prep.json',dict(code=code(),vectors=hs((ST/'vectors.npz').read_bytes()),seconds=tim,weights=WP,torch=torch.__version__,vision=torchvision.__version__,count=len(keys)))
def stage(g):return int(hs(('CCS01 partition '+str(g)).encode())[:8],16)%3!=0
def freeze():
 cache=rd(ST/'prep.json');assert cache['code']==code()and cache['vectors']==hs((ST/'vectors.npz').read_bytes());d=np.load(ST/'vectors.npz',allow_pickle=False);meta=rd(PR/'features.json');cams={k:c for g,c,k,p,a in meta if stage(g)};keys=list(d['keys']);cases=defaultdict(list)
 for i,k in enumerate(keys):
  if k not in cams:continue
  for c in (1,2,3,4):
   if cams[k]==c:continue
   rr=[j for j,z in enumerate(keys)if cams.get(z)==c];cases[f'{cams[k]}>{c}'].append([str(k),{a:[str(keys[j])for j in ranking(a,d[a],i,rr,keys)]for a in ARMS}])
 wr(ST/'ranks.json',cases);wr(O/'seal.json',dict(**cache,ranks=hs((ST/'ranks.json').read_bytes()),parent=hs((R/'reports/crossview-colour-signature/seal.json').read_bytes())))
def score():
 s=rd(O/'seal.json');assert s['ranks']==hs((ST/'ranks.json').read_bytes())and s['code']==code()and s['parent']==hs((R/'reports/crossview-colour-signature/seal.json').read_bytes());meta=rd(PR/'features.json');gold={k:g for g,c,k,p,a in meta if stage(g)};cams={k:c for g,c,k,p,a in meta if stage(g)};out={};prior=rd(R/'reports/crossview-colour-signature/measurements.json')['rows']
 for pair,cases in rd(ST/'ranks.json').items():
  c,b=map(int,pair.split('>'));gal={k for k,v in cams.items()if v==b};r={a:dict(n=0,positive=0,top1=0,top5=0,top10=0,pairs=0,hist=Counter())for a in ARMS}
  for k,arms in cases:
   true=[j for j in gal if gold[j]==gold[k]];assert len(true)<=1 and cams[k]==c
   for a,v in arms.items():
    assert len(v)==len(gal)and set(v)==gal;w=r[a];w['n']+=1;w['pairs']+=len(v)
    if true:
     rk=v.index(true[0])+1;assert rk==next(n for n,j in enumerate(v,1)if gold[j]==gold[k]);w['positive']+=1;w['top1']+=rk==1;w['top5']+=rk<=5;w['top10']+=rk<=10;w['hist'][str(rk)]+=1
  assert all(prior[pair]['A'][k]==v for k,v in r['A'].items());out[pair]=r
 wr(O/'measurements.json',dict(rows=out,ids=len(set(gold.values())),crops=len(gold),population={j:sum(x==j for x in cams.values())for j in (1,2,3,4)}));q=aggregate(out);wr(O/'summary.json',q);print(q,flush=True)
if __name__=='__main__':{'prepare':prep,'freeze':freeze,'score':score}[sys.argv[1]]()
