from spio import *
from collections import Counter,defaultdict
import statistics
def main():
 rep=json.loads((O/'results.json').read_bytes());f=D/'frozen.json';assert sha(f)==rep['seal'];man=json.loads(f.read_bytes());times=json.loads((D/'times.json').read_bytes());n=0;npix=0
 for site in ('test','val'):
  mt=source_man(site);ct=defaultdict(lambda:defaultdict(lambda:np.zeros((12,2),np.int64)));ex=Counter();paired=Counter()
  for q in imgs(site,True):
   name=q.name;pr=D/site/name;assert sha(pr)==man[site][name];gt=np.asarray(Image.open(q));x=np.asarray(Image.open(pr));a=ade(site,name,mt);m={'A':(a==42)|(a==93)|(a==87),'S':(x==1)|(x==3),'H':(x==2)|(x==3),'I':x==3};metric={}
   for k,b in m.items():
    cm=np.bincount((gt*2+b).ravel(),minlength=24).reshape(12,2)
    for key in ('all',name.split('_')[0]):ct[key][k]+=cm
    hit=cm[2,1];metric[k]=hit/max(1,cm[:11,1].sum()+cm[2,0])
   diff=m['H'].astype(np.int8)-m['A'].astype(np.int8);ex['H_new_ref']+=int(((gt==2)&(diff==1)).sum());ex['H_lost_ref']+=int(((gt==2)&(diff==-1)).sum());paired['better' if metric['H']>metric['A'] else 'worse' if metric['H']<metric['A'] else 'tie']+=1;n+=1;npix+=gt.size
  z=rep['sites'][site];assert paired==Counter(z['paired']) and ex==Counter(z['extras'])
  for key in ct:
   for k,hist in ct[key].items():
    hit=int(hist[2,1]);fp=int(hist[:11,1].sum()-hit);fn=int(hist[2,0]);assert [hit,fp,fn]==z['counts'][key][k]
    if key=='all':
     col=hist[:,1].copy();col[[2,11]]=0;assert col.tolist()==z['fp_by_reference'][k]
  tm=[statistics.median(r[j] for r in times[site][1:]) for j in (0,1)];assert np.allclose(tm,z['median_512_1024_ms'])
 dump(D/'cpu.json',dict(mismatches=0,frames=n,pixels=npix,mask_decisions=npix*4));print(n,npix)
if __name__=='__main__':main()
