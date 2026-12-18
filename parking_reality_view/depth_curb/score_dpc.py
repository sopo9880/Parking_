from dp_io import *
from curb import *
from collections import Counter,defaultdict
def main():
 seal=D/'sealed.json';assert sha(seal)==(D/'seal.txt').read_text();man=json.loads(seal.read_bytes());rows=defaultdict(lambda:defaultdict(Counter));totals=defaultdict(Counter)
 for j,f in enumerate(inputs('valannot')):
  k=MASK/(f.stem+'.npz');assert sha(k)==man[k.name];x=np.load(k,allow_pickle=False);pos,arms,ok=freeze(**x);g=np.asarray(Image.open(f)).ravel()[pos];assert g.size==0 or g.max()<=11
  for block in ('all',str(j*4//101)):
   z=totals[block];z['frames']+=1;z['planes']+=int(ok);z['candidates']+=len(g);z['eligible']+=int(np.sum(g!=11));z['true_road']+=int(np.sum(g==3));z['true_pavement']+=int(np.sum(g==4));z['other_valid']+=int(np.sum(~np.isin(g,(3,4,11))))
   for tag,a in arms.items():rows[block][tag].update(summary(a,g))
 def acc(r):return r['correct']/r['issued'] if r['issued'] else None
 r=rows['all'];k,e,f=[r[q] for q in 'KEF'];a,b,c=acc(k),acc(e),acc(f);assert k['raw_issued']==e['raw_issued'];bb=[]
 for i in range(4):
  u,v=[acc(rows[str(i)][j]) for j in 'KE'];bb.append(u is not None and v is not None and u>=v)
 crit=[a is not None and b is not None and a>=b+.03,k['issued']>=.40*totals['all']['eligible'],e['pavement_as_road']>0 and k['pavement_as_road']<=.75*e['pavement_as_road'],e['road_correct']>0 and k['road_correct']>=.95*e['road_correct'],a is not None and c is not None and a>=c+.02,sum(bb)>=3];out=dict(seal=sha(seal),criteria=crit,blocks=rows,totals=totals);dump(O/'results.json',out);print(crit,totals['all'],r)
if __name__=='__main__':main()

