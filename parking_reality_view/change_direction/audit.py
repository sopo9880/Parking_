from pcio import *
import importlib.util
sys.path.insert(0,str(R/'natural_vacancy_pairs'));v=importlib.util.spec_from_file_location('nvp_independent',R/'natural_vacancy_pairs/audit.py');nv=importlib.util.module_from_spec(v);v.loader.exec_module(nv)
def compare(a,b):return int(a>=b+.5)-int(a<=b-.5)
def main():
 data=json.loads((O/'results.json').read_bytes());fr=D/'frozen.json';assert sha(fr)==data['seal'];plans,old=setup();mats=json.loads(fr.read_bytes());ng=0;nd=0;nc=0
 for name,rows in plans.items():
  box=np.asarray(old[name]['anchors'])*[1280,720,1280,720];mat={k:np.zeros((3,3),int) for k in 'KDASM'};labs,_=nv.endpoints(name,rows);unknown=0
  for j,row in enumerate(rows):
   x=np.load(D/f'{name}_{j:03d}.npz');delta=(x['r'][1]-x['r'][0]).tolist();import statistics;med=statistics.median(delta);k=[compare(t,med) for t in delta];d=[compare(t,0) for t in delta];a=[int(y>=0)-int(z>=0) for z,y in x['r'].T];pred={'K':k,'D':d,'A':a}
   for arm,var in [('S','s'),('M','m')]:
    val=(x[var][1]-x[var][0]).tolist();ii=list(range(len(val)));hi=set(sorted(ii,key=lambda i:(-val[i],i))[:k.count(1)]);lo=set(sorted((i for i in ii if i not in hi),key=lambda i:(val[i],i))[:k.count(-1)]);pred[arm]=[int(i in hi)-int(i in lo) for i in ii]
   assert pred==mats[name][j];ng+=len(box)*5;ab,b=[nv.source_ref(box,labs[str(i)]) for i in row['id']]
   for i in range(len(box)):
    if i not in ab or i not in b or not nv.same2(ab[i][1],b[i][1]):unknown+=1;continue
    target=int(b[i][0])-int(ab[i][0]);nd+=1
    for key in mat:mat[key][target+1,pred[key][i]+1]+=1
   nc+=1
  out=data['sites'][name];assert unknown==out['unknown']
  for k,a in mat.items():assert a.tolist()==out['matrices'][k]
 dump(D/'cpu.json',dict(mismatches=0,pairs=nc,predicted_directions=ng,registered_pairs=nd));print(nc,ng,nd)
if __name__=='__main__':main()
