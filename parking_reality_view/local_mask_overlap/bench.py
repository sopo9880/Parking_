from pathlib import Path
import os,sys,hashlib,json,time,itertools
from collections import Counter
P=Path(__file__).resolve().parent;ROOT=P.parent;O=ROOT/'reports/local-mask-overlap';BASE=Path(os.environ['LOCALAPPDATA'])
sys.path.insert(0,str(ROOT/'vehicle_masks'));from data import LAB,load,canvas,cv2
from registry import locked,open_packet
sys.path.insert(0,str(ROOT/'mask_duplicate_guard'));from mdg import decide
sys.path.insert(0,str(ROOT/'observation_map'));from io_public import group
from overlap import graph,select,np
from lmo_stats import calc
def sh(b):return hashlib.sha256(b).hexdigest()
def put(p,x):
 p.write_bytes((json.dumps(x,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode())
def getbins():
 pool=locked();ms=BASE/'ParkingMaskDuplicateGuard01';z=load(ms/'seal.json');assert sh((ms/'seal.json').read_bytes())==load(ROOT/'reports/mask-duplicate-guard/seal.json')['hash'];pub={}
 for id,h in z['records'].items():
    i=int(id);r=pool['public'][i];g=group(r);pub.setdefault(g,[]).append((sh(('LMO01:'+r['pixel']).encode()),i,h))
 def packet(kind,i):
    r=pool[kind][i];v=[]
    for j in range(3 if kind=='site'else 1):
       q=open_packet(i,j,r,LAB/kind/f'{i:04d}-{j}.json');v.append((q['boxes']['Y'],q['masks']['Y'],tuple(r['size'][::-1])))
    return v
 pu=[]
 for g,li in sorted(pub.items()):
    for _,i,h in sorted(li)[:8]:
       f=ms/'records'/f'{i}.json';assert sh(f.read_bytes())==h;rows=packet('public',i);assert load(f)['b']==rows[0][0];pu.append(rows)
 sr=pool['site'];ix=[i for i,r in enumerate(sr)if r['review_key']or(r['tick']is not None and r['tick']>=3000)];assert len(ix)==136;si=[packet('site',ix[(2*j+1)*len(ix)//48])for j in range(24)];assert len(pub)==12;return {'public':pu,'field':si}
def main():
 cv2.setNumThreads(1);ds=getbins();out={};sc={n:sh((P/n).read_bytes())for n in ('bench.py','overlap.py','lmo_stats.py')}
 for name,stream in ds.items():
    hist={a:Counter()for a in 'FLP'};sz=Counter();n=panels=pairs=edges=masks=wins=0
    def run(rows,arm):return [graph(b,it,s,arm)for b,it,s in rows]
    for a in 'FLP':run(stream[0],a)
    for i,rows in enumerate(stream):
       n+=1;panels+=len(rows);masks+=sum(len(it)for _,it,_ in rows);tm={a:[]for a in 'FLP'};vv={}
       for j in range(3):
          order='FLP'[(i+j)%3:]+'FLP'[:(i+j)%3]
          for a in order:
             start=time.perf_counter_ns();v=run(rows,a);elapsed=(time.perf_counter_ns()-start)/1e6;tm[a].append(elapsed);vv[a]=v
       for a in 'FLP':
          med=float(np.median(tm[a]));hist[a][int(round(med*100))]+=1;sz[a]+=sum(bytes for _,bytes in vv[a])
       wins+=np.median(tm['P'])<np.median(tm['F'])
       for k,(b,it,shape)in enumerate(rows):
          g=vv['F'][k][0];assert g==vv['L'][k][0]==vv['P'][k][0];pairs+=len(g);edges+=sum(v[-1]for v in g);arr=np.array([canvas(q,shape)for q in it],np.uint8).reshape((len(b),*shape))
          for order in [np.arange(len(b)),np.arange(len(b))[::-1],np.random.default_rng(105+i).permutation(len(b))]:
             c=np.zeros(len(b));c[order]=np.arange(len(b),0,-1);keep,lost,_=decide(b,arr,c);z=select(g,order.tolist());assert z==(keep['M'],lost['M'])
    out[name]=dict(n=n,panels=panels,masks=masks,pairs=pairs,edges=edges,hist=hist,bytes=sz,wins=int(wins),mismatch=0);print(name,n,masks,pairs,flush=True)
 d=dict(code=sc,sets=out);q=calc(d)
 for k,v in out.items():
    for a in 'FLP':
       data=[x/100 for x,n in v['hist'][a].items()for _ in range(n)];assert np.allclose(np.percentile(data,[50,95]),[q['sets'][k][a][i]for i in ('median_ms','p95_ms')])
 put(O/'measurements.json',d);put(O/'summary.json',q);print(q)
if __name__=='__main__':main()

