from lxio import *
import importlib.util,statistics
sys.path.insert(0,str(R/'natural_vacancy_pairs'));v=importlib.util.spec_from_file_location('nvp_independent',R/'natural_vacancy_pairs/audit.py');nv=importlib.util.module_from_spec(v);v.loader.exec_module(nv)
def main():
 data=json.loads((O/'results.json').read_bytes());pl=json.loads((D/'plan.json').read_bytes());f=D/'frozen.json';assert sha(f)==data['seal'];z=json.loads(f.read_bytes());old=ic.backing()[0];n=0;nc=0;nd=0
 for s,rows in pl.items():
  a=np.asarray(old[s]['anchors'])*[1280,720,1280,720];labs,_=nv.endpoints(s,rows);m={k:np.zeros((3,3),int) for k in 'BLM'};un=0;glog={'L':[],'M':[]}
  for j,r in enumerate(rows):
   v=z[s]['rows'][j];src=np.load(D/f'{s}_{j:03d}.npz');glog['L'].extend(np.abs(np.log(src['gl'].ravel())).tolist());glog['M'].extend(np.abs(np.log(src['gm'].ravel())).tolist());gt=[nv.source_ref(a,labs[str(i)]) if str(i) in labs else {} for i in r['id']];u,w=gt
   for k in m:
    x,y=src[k];delta=y-x;md=statistics.median(map(float,delta));tr=[int(v>=md+.5)-int(v<=md-.5) for v in delta];assert tr==v['arms'][k];nc+=len(tr)
   for i in range(len(a)):
    if i not in u or i not in w or not nv.same2(u[i][1],w[i][1]):un+=1;continue
    y=w[i][0]-u[i][0];nd+=1
    for k in m:m[k][1+y,1+v['arms'][k][i]]+=1
   n+=1
  ss=data['sites'][s];assert un==ss['unknown'] and all(val.tolist()==ss['matrices'][k] for k,val in m.items())
  assert all(abs(statistics.median(t)-ss['median_absolute_log_gain'][k])<1e-12 for k,t in glog.items())
 dump(D/'cpu.json',dict(mismatches=0,pairs=n,directions=nc,registered=nd));print(n,nc,nd)
if __name__=='__main__':main()
