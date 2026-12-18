from pathlib import Path,PurePosixPath
import os,sys,struct,zlib,hashlib,io,json,zipfile,re,urllib.request
from PIL import Image
from gallery import *
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/causal-crop-gallery';ST=Path(os.environ['LOCALAPPDATA'])/'ParkingCausalCropGallery01';OLD=ST.parent/'ParkingCoarseEmbeddingTransfer01';PR=ST.parent/'ParkingCrossviewColourSignature01';INDEX=ST.parent/'ParkingClockGeometry/public-rhd/index';URL='https://researchdata.bath.ac.uk/1574/1/RoundaboutHD.zip';TOTAL=8075314494;WT=Path.home()/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth'
def hs(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,d):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(d,sort_keys=True,separators=(',',':'))+'\n').encode())
def code():return {n:hs((P/n).read_bytes())for n in ('run.py','gallery.py','protocol.md')}
def stage(g):return int(hs(('CCS01 partition '+str(g)).encode())[:8],16)%3!=0
def prepare():
 import torch
 from torchvision.models import resnet18
 sys.path.insert(0,str(R/'coarse_embedding_transfer'));from vectors import small,view,unit
 prev=rd(R/'reports/coarse-embedding-transfer/seal.json');old=rd(R/'reports/crossview-colour-signature/seal.json');assert hs((OLD/'vectors.npz').read_bytes())==prev['vectors']and hs(WT.read_bytes())==prev['weights'];ib=INDEX.read_bytes();zf=zipfile.ZipFile(io.BytesIO(ib));assert hs(ib)==old['index'];start,end=rd(PR/'source.json')['range'];assert end-start==old['bytes_received']<40_000_000
 req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end-1}','Accept-Encoding':'identity'})
 with urllib.request.urlopen(req,timeout=90) as f:
  assert f.status==206 and f.headers['Content-Range']==f'bytes {start}-{end-1}/{TOTAL}';chunk=f.read(end-start+1);assert len(chunk)==end-start
 dig=hashlib.sha256();meta=[];imgs={}
 for z in zf.infolist():
  if '/query_images/'not in z.filename or not z.filename.endswith('.jpg'):continue
  j=z.header_offset+TOTAL-len(ib)-start;n,e=struct.unpack_from('<HH',chunk,j+26);assert chunk[j:j+4]==b'PK\x03\x04' and chunk[j+30:j+30+n].decode()==z.filename;j+=30+n+e;raw=zlib.decompress(chunk[j:j+z.compress_size],-15);assert len(raw)==z.file_size and zlib.crc32(raw)==z.CRC;k=hs(raw);dig.update(bytes.fromhex(k))
  g,c,t=map(int,re.fullmatch(r'(\d+)_cam(\d+)_(\d+)',PurePosixPath(z.filename).stem).groups())
  if stage(g):
   with Image.open(io.BytesIO(raw))as im:imgs[k]=small(im)
   meta.append((k,hs(f'CCG local {c}/{g}'.encode()),c,t,g))
 assert dig.hexdigest()==old['decoded_digest']and len(imgs)==len(meta);del chunk
 with np.load(OLD/'vectors.npz',allow_pickle=False)as f:cache=dict(zip(f['keys'],f['C']))
 # Compute ALL selected frames to independently cross-check previous representative embeddings.
 keys=sorted(imgs);torch.set_num_threads(2);net=resnet18(weights=None);net.load_state_dict(torch.load(WT,map_location='cpu',weights_only=True));net.fc=torch.nn.Identity();net.eval()
 mu=torch.tensor([.485,.456,.406]).reshape(1,3,1,1);sd=torch.tensor([.229,.224,.225]).reshape(1,3,1,1);vs=[]
 with torch.inference_mode():
  for j in range(0,len(keys),16):
   inp=np.stack([view(imgs[k],'C')for k in keys[j:j+16]]);x=torch.from_numpy(inp).permute(0,3,1,2).float()/255;vs.extend(net((x-mu)/sd).numpy())
 v=unit(np.array(vs,float));score=[float(v[i]@cache[k])for i,k in enumerate(keys)if k in cache];assert len(score)==571 and min(score)>1-1e-6;ST.mkdir(exist_ok=True);np.savez_compressed(ST/'v.npz',keys=keys,v=v);wr(ST/'images.json',meta);wr(ST/'input.json',dict(n=len(meta),verified=len(score),min_cos=min(score),v=hs((ST/'v.npz').read_bytes()),meta=hs((ST/'images.json').read_bytes()),weights=prev['weights'],source=old['decoded_digest']))
def freeze():
 d=rd(ST/'input.json');assert d['v']==hs((ST/'v.npz').read_bytes())and d['meta']==hs((ST/'images.json').read_bytes())
 meta=[(k,local,c,t)for k,local,c,t,_ in rd(ST/'images.json')];first={}
 for k,l,c,t in meta:
  if l not in first or (t,k)<first[l]:first[l]=(t,k)
 with np.load(ST/'v.npz',allow_pickle=False)as f:vec=dict(zip(f['keys'],f['v']))
 frame={k:t for k,l,c,t in meta};out=defaultdict(list)
 for k,l,c,t in meta:
  if k!=first[l][1]:continue
  for b in range(1,5):
   if c==b:continue
   d0={str(w):rank(k,recent(meta,b,t,w),vec,frame)for w in WINDOWS};out[f'{c}>{b}'].append((k,d0))
 wr(ST/'ranks.json',out);wr(O/'seal.json',dict(code=code(),source=d['source'],weights=d['weights'],frames=d['n'],representative_checks=d['verified'],min_cos=d['min_cos'],inputs=d['meta'],sealed_ranks=hs((ST/'ranks.json').read_bytes()),windows=WINDOWS))
def score():
 s=rd(O/'seal.json');assert s['sealed_ranks']==hs((ST/'ranks.json').read_bytes())and s['code']==code()and s['inputs']==hs((ST/'images.json').read_bytes());meta=rd(ST/'images.json');rec={k:(l,c,t,g)for k,l,c,t,g in meta};pop={c:{g for k,l,j,t,g in meta if j==c}for c in range(1,5)};rows={}
 for pair,qq in rd(ST/'ranks.json').items():
  ca,cb=map(int,pair.split('>'));zz={str(w):{a:{k:0 for k in ('n','ans','pairs','in_camera','any_prior','prior','future_only','too_old','absent','top1','top5','wrong_no_prior','wrong_with_prior')}for a in ARMS}for w in WINDOWS}
  for k,ws in qq:
   _,c,t,g=rec[k];assert c==ca;allref=any(b==cb and y==g and f<t for key,l,b,f,y in meta);inc=g in pop[cb]
   for w in WINDOWS:
    options={(l,max((f,key)for key,ll,b,f,y in meta if ll==l and b==cb and 0<t-f<=15*w)[1])for l in {ll for key,ll,b,f,y in meta if b==cb and 0<t-f<=15*w}};set0={j for l,j in options};match={j for j in set0 if rec[j][-1]==g};assert len(match)<=1;ww=ws[str(w)]
    for a,v in ww.items():
     assert set(v)==set0 and len(v)==len(set0);r=zz[str(w)][a];pos=bool(match);r['n']+=1;r['ans']+=bool(v);r['pairs']+=len(v);r['in_camera']+=inc;r['any_prior']+=allref;r['prior']+=pos;r['future_only']+=inc and not allref;r['too_old']+=allref and not pos;r['absent']+=not inc;hit=bool(v and v[0]in match);r['top1']+=hit;r['top5']+=bool(match.intersection(v[:5]));r['wrong_no_prior']+=bool(v) and not pos;r['wrong_with_prior']+=bool(v) and pos and not hit
  rows[pair]=zz
 wr(O/'measurements.json',dict(rows=rows,unique_labels=len(set(x[-1]for x in rec.values())),source_groups=len(set(x[0]for x in rec.values()))));q=aggregate(rows);wr(O/'summary.json',q);print(q['gates']);print([(w,q['total'][str(w)]['C'])for w in WINDOWS]);print('T/J90',q['total']['90']['T']['top1'],q['total']['90']['J']['top1'])
if __name__=='__main__':{'prepare':prepare,'freeze':freeze,'score':score}[sys.argv[1]]()
