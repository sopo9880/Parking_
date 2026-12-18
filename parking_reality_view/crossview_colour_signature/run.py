from pathlib import Path,PurePosixPath
import os,sys,struct,zlib,hashlib,io,json,zipfile,re,urllib.request
from collections import defaultdict
from appearance import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/crossview-colour-signature';ST=Path(os.environ['LOCALAPPDATA'])/'ParkingCrossviewColourSignature01';INDEX=ST.parent/'ParkingClockGeometry/public-rhd/index';IND='66f4388426cbdd02fd81ee8682abcae14bd9a6437a7f9c76a952a390bd5f9752';URL='https://researchdata.bath.ac.uk/1574/1/RoundaboutHD.zip';TOTAL=8075314494
def sha(b):return hashlib.sha256(b).hexdigest()
def wr(p,v):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(v,sort_keys=True,indent=1)+'\n').encode())
def rd(p):return json.loads(p.read_bytes())
def code():return {f:sha((P/f).read_bytes())for f in ('run.py','appearance.py','protocol.md')}
def prepare():
 b=INDEX.read_bytes();assert sha(b)==IND;add=TOTAL-len(b);z=zipfile.ZipFile(io.BytesIO(b));vs=[f for f in z.infolist() if '/query_images/'in f.filename and f.filename.endswith('.jpg')];assert len(vs)==1171 and all(v.compress_type==8 for v in vs)
 begin=min(x.header_offset+add for x in vs);end=max(x.header_offset+add+x.compress_size+512 for x in vs);assert 0<end-begin<40_000_000
 # Reject entire-file replies. Only the small public query partition is retrieved into RAM.
 req=urllib.request.Request(URL,headers={'Range':f'bytes={begin}-{end-1}','Accept-Encoding':'identity'})
 with urllib.request.urlopen(req,timeout=90) as f:
  assert f.status==206 and f.headers.get('Content-Range')==f'bytes {begin}-{end-1}/{TOTAL}',str(f.headers.get('Content-Range'));chunk=f.read(end-begin+1);assert len(chunk)==end-begin
 used={};h=hashlib.sha256()
 for v in vs:
  ix=v.header_offset+add-begin;assert chunk[ix:ix+4]==b'PK\x03\x04';l,e=struct.unpack_from('<HH',chunk,ix+26);assert chunk[ix+30:ix+30+l].decode()==v.filename;at=ix+30+l+e;raw=zlib.decompress(chunk[at:at+v.compress_size],-15);assert len(raw)==v.file_size and zlib.crc32(raw)==v.CRC;h.update(bytes.fromhex(sha(raw)))
  g,c,t=re.fullmatch(r'(\d+)_cam(\d+)_(\d+)',PurePosixPath(v.filename).stem).groups()
  with Image.open(io.BytesIO(raw)) as im:
   pix=coarse(im).astype(int).tolist();aspect=np.log(im.width/im.height)
  used.setdefault((int(g),int(c)),[]).append([int(t),sha(raw),pix,float(aspect)])
 # Deterministic one crop per identity-camera; no raw image or pixel array is released.
 samples=[]
 for (g,c),v in sorted(used.items()):
  v.sort();t,k,p,a=v[(len(v)-1)//2];samples.append([g,c,k,p,a])
 assert len({v[2]for v in samples})==len(samples);wr(ST/'features.json',samples);wr(ST/'source.json',dict(n=len(vs),digest=h.hexdigest(),nbytes=len(chunk),range=[begin,end],rows=len(samples),file=sha((ST/'features.json').read_bytes())))
def stage(g):return int(sha(('CCS01 partition '+str(g)).encode())[:8],16)%3!=0
def freeze():
 desc=rd(ST/'source.json');assert desc['file']==sha((ST/'features.json').read_bytes());rows=rd(ST/'features.json');dev=[(c,np.asarray(p,float))for g,c,k,p,a in rows if not stage(g)];off=fit(dev);ev=sorted((k,c,np.asarray(p,float),a) for g,c,k,p,a in rows if stage(g));assert len(off)==4;feat=[features(c,p,a,off)for k,c,p,a in ev];ff={a:np.stack([f[a]for f in feat])for a in ARMS};ks=[x[0]for x in ev];cases=defaultdict(list)
 for i,(k,c,p,a)in enumerate(ev):
  for b in range(1,5):
   if c==b:continue
   gallery=[j for j,v in enumerate(ev)if v[1]==b];q=ranks(ff,ks,gallery,i);cases[f'{c}>{b}'].append([k,{method:[ks[j]for j in v]for method,v in q.items()}])
 wr(ST/'rank.json',cases);wr(O/'seal.json',dict(code=code(),index=IND,all_query_crops=desc['n'],decoded_digest=desc['digest'],bytes_received=desc['nbytes'],selected=desc['rows'],development=len(dev),evaluation=len(ev),crop_selection_hash=desc['file'],ranks_hash=sha((ST/'rank.json').read_bytes())))
def score():
 s=rd(O/'seal.json');assert s['code']==code()and s['crop_selection_hash']==sha((ST/'features.json').read_bytes())and s['ranks_hash']==sha((ST/'rank.json').read_bytes());rows=rd(ST/'features.json');gold={k:g for g,c,k,p,a in rows if stage(g)};cs={k:c for g,c,k,p,a in rows if stage(g)};out={}
 for pair,qs in rd(ST/'rank.json').items():
  c,b=map(int,pair.split('>'));gallery={k for k in gold if cs[k]==b};assert len(gallery)==len({gold[k] for k in gallery});r={a:dict(n=0,positive=0,top1=0,top5=0,top10=0,pairs=0,random5=0.,hist=Counter())for a in ARMS}
  for k,arms in qs:
   assert cs[k]==c;true=[z for z in gallery if gold[z]==gold[k]]
   for a,v in arms.items():
    assert len(v)==len(gallery) and set(v)==gallery;w=r[a];w['n']+=1;w['pairs']+=len(v)
    if true:
     rank=v.index(true[0])+1;assert rank==next(i for i,z in enumerate(v,1) if gold[z]==gold[k]);w['positive']+=1;w['random5']+=min(5,len(v))/len(v);w['hist'][str(rank)]+=1;w['top1']+=rank==1;w['top5']+=rank<=5;w['top10']+=rank<=10
  out[pair]=r
 wr(O/'measurements.json',dict(rows=out,eval_ids=len(set(gold.values())),per_camera={c:sum(x==c for x in cs.values())for c in range(1,5)}));q=sumup(out);wr(O/'summary.json',q);print(q)
if __name__=='__main__':{'prepare':prepare,'freeze':freeze,'score':score}[sys.argv[1]]()
