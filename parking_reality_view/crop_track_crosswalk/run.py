from pathlib import Path,PurePosixPath
import os,sys,struct,zlib,hashlib,io,json,zipfile,re,urllib.request
from PIL import Image
from joins import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/crop-track-crosswalk';ST=Path(os.environ['LOCALAPPDATA'])/'ParkingCropTrackCrosswalk01';F=ST.parent/'ParkingClockGeometry/public-rhd';PRE=P.parent/'reports/crossview-colour-signature/seal.json';PIN='bc6bb7926c84e700d53784bda9909a4764b7ba70e1cacdc440463540816017c7';URL='https://researchdata.bath.ac.uk/1574/1/RoundaboutHD.zip';TOTAL=8075314494
def hs(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,d):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(d,sort_keys=True,indent=1)+'\n').encode())
def code():return {f:hs((P/f).read_bytes())for f in ('joins.py','run.py','protocol.md')}
def prepare():
 ref=rd(PRE);ib=(F/'index').read_bytes();assert hs(ib)==ref['index'];zf=zipfile.ZipFile(io.BytesIO(ib));vs=[z for z in zf.infolist()if '/query_images/'in z.filename and z.filename.endswith('.jpg')]
 begin=min(x.header_offset+TOTAL-len(ib) for x in vs);end=max(x.header_offset+TOTAL-len(ib)+x.compress_size+512 for x in vs);assert end-begin==ref['bytes_received']<40_000_000
 req=urllib.request.Request(URL,headers={'Range':f'bytes={begin}-{end-1}','Accept-Encoding':'identity'})
 with urllib.request.urlopen(req,timeout=90)as f:
  assert f.status==206 and f.headers['Content-Range']==f'bytes {begin}-{end-1}/{TOTAL}';buf=f.read(end-begin+1);assert len(buf)==end-begin
 s=hashlib.sha256();rows=[]
 for v in vs:
  j=v.header_offset+TOTAL-len(ib)-begin;n,e=struct.unpack_from('<HH',buf,j+26);assert buf[j:j+4]==b'PK\x03\x04' and buf[j+30:j+30+n].decode()==v.filename;at=j+30+n+e;raw=zlib.decompress(buf[at:at+v.compress_size],-15);assert v.CRC==zlib.crc32(raw)and len(raw)==v.file_size;s.update(hashlib.sha256(raw).digest())
  g,c,t=map(int,re.fullmatch(r'(\d+)_cam(\d+)_(\d+)',PurePosixPath(v.filename).stem).groups())
  with Image.open(io.BytesIO(raw))as im:w,h=im.size
  rows.append([g,c,t,w,h])
 assert s.hexdigest()==ref['decoded_digest']and len(rows)==1171;wr(ST/'dimensions.json',rows)
def data():
 assert hs((F/'boxes').read_bytes())==PIN;return makeindex(np.loadtxt(F/'boxes',usecols=range(7)))
def freeze():
 rows=rd(ST/'dimensions.json');m=infer(rows,data());wr(ST/'folds.json',[[g,c,z]for (g,c),z in sorted(m.items())]);wr(O/'seal.json',dict(code=code(),source=PIN,dims=hs((ST/'dimensions.json').read_bytes()),folds=hs((ST/'folds.json').read_bytes()),parent=hs(PRE.read_bytes()),n=len(rows),nc=len(m)))
def score():
 s=rd(O/'seal.json');assert s['code']==code()and s['dims']==hs((ST/'dimensions.json').read_bytes())and s['folds']==hs((ST/'folds.json').read_bytes())and s['parent']==hs(PRE.read_bytes());rows=rd(ST/'dimensions.json');idx=data();m={(g,c):z for g,c,z in rd(ST/'folds.json')};out={str(c):{a:{k:0 for k in ('n','ans','time','shape','shifted','contradicted','unique_frame_shape')}for a in ARMS}for c in range(1,5)};explicit=Counter()
 for g,c,t,w,h in rows:
  tt,ss=options(idx,c,t,w,h);_,shift=options(idx,c,(t-1+137)%9000+1,w,h)
  for off in (-1,0,1):explicit[str(off)]+=any(i==g for i,_,_ in idx.get((c,t+off),[]))
  for a,i in m[g,c].items():
   z=out[str(c)][a];z['n']+=1
   if i is None:continue
   z['ans']+=1;z['time']+=int(i in tt);z['shape']+=int(i in ss);z['shifted']+=int(i in shift);z['contradicted']+=int(i not in tt);z['unique_frame_shape']+=ss=={i}
   # Independent existence test for the predicted track, without constructing candidate sets.
   matches=[(f,j)for f in (-1,0,1)for j in idx.get((c,t+f),[])if j[0]==i];assert bool(matches)==(i in tt)and any(max(abs(j[1]-w),abs(j[2]-h))<=2 for f,j in matches)==(i in ss)
 cons={}
 for a in ARMS:
  src=defaultdict(set);dst=defaultdict(set)
  for (g,c),z in m.items():
   i=z[a]
   if i is not None:src[g].add(i);dst[i].add(g)
  cons[a]=dict(source_answered=len(src),target_used=len(dst),conflicting_source=sum(len(v)>1 for v in src.values()),colliding_target=sum(len(v)>1 for v in dst.values()))
 d=dict(rows=out,consistency=cons,direct_exact_offsets=explicit,source_labels=len(set(z[0]for z in rows)));wr(O/'measurements.json',d);q=aggregate(out,cons);wr(O/'summary.json',q);print(q,cons)
if __name__=='__main__':{'prepare':prepare,'freeze':freeze,'score':score}[sys.argv[1]]()
