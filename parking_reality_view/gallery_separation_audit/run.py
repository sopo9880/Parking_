from pathlib import Path,PurePosixPath
import os,sys,hashlib,json,zipfile,re,urllib.request,zlib,struct,time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from control import *
P=Path(__file__).resolve().parent;O=P.parent/'reports/gallery-separation-audit';S=Path(os.environ['LOCALAPPDATA'])/'ParkingGallerySeparationAudit01';F=S.parent/'ParkingClockGeometry/public-rhd/index';C=S.parent/'ParkingCausalCropGallery01';IND='66f4388426cbdd02fd81ee8682abcae14bd9a6437a7f9c76a952a390bd5f9752';URL='https://researchdata.bath.ac.uk/1574/1/RoundaboutHD.zip';TOTAL=8075314494
def hs(b):return hashlib.sha256(b).hexdigest()
def rd(p):return json.loads(p.read_bytes())
def wr(p,v):p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes((json.dumps(v,sort_keys=True,separators=(',',':'))+'\n').encode())
def code():return {n:hs((P/n).read_bytes())for n in ('run.py','control.py','protocol.md')}
def read():
 assert hs(F.read_bytes())==IND;z=zipfile.ZipFile(F);d=defaultdict(list)
 for f in z.infolist():
  parts=PurePosixPath(f.filename).parts
  if len(parts)!=4 or not parts[-1].endswith('.jpg')or parts[2]not in('query_images','test_images','train_images'):continue
  g,c,t=map(int,re.fullmatch(r'(\d+)_cam(\d+)_(\d+)',PurePosixPath(f.filename).stem).groups());d[parts[2]].append((parts[-1],c,t,f.file_size,f.CRC,g,f))
 assert [len(d[k])for k in ('query_images','test_images','train_images')]==[1171,23225,41126];return d
def paired_check(z,k):
 start=TOTAL-F.stat().st_size+z.header_offset;length=30+len(z.filename.encode())+256+z.compress_size;assert length<=220_000
 req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{start+length-1}','Accept-Encoding':'identity'})
 for attempt in range(3):
  try:
   with urllib.request.urlopen(req,timeout=35)as f:
    assert f.status==206 and f.headers['Content-Range']==f'bytes {start}-{start+length-1}/{TOTAL}';b=f.read(length+1);assert len(b)==length
   n,e=struct.unpack_from('<HH',b,26);assert b[:4]==b'PK\x03\x04'and b[30:30+n].decode()==z.filename;j=30+n+e;raw=zlib.decompress(b[j:j+z.compress_size],-15);assert len(raw)==z.file_size and zlib.crc32(raw)==z.CRC;return int(hs(raw)==k),length
  except OSError:
   if attempt==2:raise
   time.sleep(1+attempt)
def audit():
 d=read();q=d['query_images'];source={x[0]:x for x in q};parent=rd(P.parent/'reports/causal-crop-gallery/seal.json');assert hs((C/'images.json').read_bytes())==parent['inputs'];cached={(g,c,t):k for k,_,c,t,g in rd(C/'images.json')};result={}
 for name in ('test_images','train_images'):
  v=d[name];look={x[0]:x for x in v};assert len(v)==len(look);by=defaultdict(list)
  for x in v:by[x[3:5]].append(x)
  names=sum(x[0]in look for x in q);over=[x for x in q if x[3:5]in by];pairs=[(x,y)for x in over for y in by[x[3:5]]];opts=[]
  for cam in (1,2,3,4):
   pool=sorted([(x,y)for x,y in pairs if x[1]==cam and x[0]==y[0]and(x[5],x[1],x[2])in cached and y[-1].compress_size<200000],key=lambda u:hs(('GSA01 '+name+u[0][0]).encode()))
   opts.extend(pool[:3])
  with ThreadPoolExecutor(max_workers=3)as ex:ans=list(ex.map(lambda z:paired_check(z[1][-1],cached[z[0][5],z[0][1],z[0][2]]),opts))
  result[name]=dict(photos=len(v),shared_names=names,matching_fingerprint_queries=len(over),matching_pairs=len(pairs),same_name_pairs=sum(x[0]==y[0] for x,y in pairs),different_camera_pairs=sum(x[1]!=y[1]for x,y in pairs),sha_sample=len(ans),sha_equal=sum(x[0]for x in ans),bytes_read=sum(x[1]for x in ans))
 wr(O/'archive_audit.json',result);print('sample audit',result,flush=True)
def freeze():
 d=read();q=d['query_images'];g=d['test_images'];gal=np.array([x[1:5]for x in g],dtype=np.int64);noise=shaindex=hs(F.read_bytes());out=[ranks(x[1:5],gal)for x in q];wr(S/'ranks.json',out);wr(O/'seal.json',dict(code=code(),source=shaindex,rank=hs((S/'ranks.json').read_bytes()),audit=hs((O/'archive_audit.json').read_bytes()),query=len(q),gallery=len(g)))
def score():
 s=rd(O/'seal.json');assert s['code']==code()and s['rank']==hs((S/'ranks.json').read_bytes());d=read();q=d['query_images'];g=d['test_images'];lab=np.array([x[5]for x in g]);cams=np.array([x[1]for x in g]);ts=np.array([x[2]for x in g]);crc=np.array([x[4]for x in g]);sz=np.array([x[3]for x in g]);out={}
 for v,r in zip(q,rd(S/'ranks.json'),strict=True):
  key,c,t,size,cr,gold,_=v;rows=out.setdefault(str(c),{a:{k:0 for k in ('n','answered','eligible','top1','top5','same_camera_at1','same_camera_true1','fingerprint_at1','options')}for a in ARMS})
  for a,(n,rr)in r.items():
   dupe=(crc==cr)&(sz==size);valid={'K':dupe if n else np.zeros(len(g),bool),'A':np.ones(len(g),bool),'B':~dupe,'W':~(dupe|((cams==c)&(abs(ts-t)<=45))),'X':cams!=c,'Y':cams!=c}[a];assert int(valid.sum())==n and all(valid[j]for j in rr);w=rows[a];w['n']+=1;w['options']+=n;w['answered']+=bool(rr);w['eligible']+=int(np.any(valid&(lab==gold)));w['top5']+=int(any(lab[j]==gold for j in rr));w['top1']+=int(bool(rr) and lab[rr[0]]==gold);w['same_camera_at1']+=int(bool(rr) and cams[rr[0]]==c);w['same_camera_true1']+=int(bool(rr) and cams[rr[0]]==c and lab[rr[0]]==gold);w['fingerprint_at1']+=int(bool(rr)and dupe[rr[0]])
 q=aggregate(out);wr(O/'measurements.json',out);wr(O/'summary.json',q);print(q)
if __name__=='__main__':{'audit':audit,'freeze':freeze,'score':score}[sys.argv[1]]()
