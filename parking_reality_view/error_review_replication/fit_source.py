from err_common import *
sys.path.insert(0,str(ROOT/'crop_error_transfer'));import run_study as base
from visual import train,np
def main():
 dt=base.feature_inputs();x0={};y0={};models={};d={};raw={}
 for name,records in dt.items():
    x,_=base.arrays(records);lab,valid=base.labels(name,records);x0[name]=x['C'][valid];y0[name]=lab[valid]
 for name in sorted([*dt,'pooled']):
    x=np.concatenate(list(x0.values())) if name=='pooled' else x0[name];y=np.concatenate(list(y0.values())) if name=='pooled' else y0[name];m,s,a,res=train(x,y)
    models[name]=[v.tolist() for v in (m,s,a)];d[name]=dict(n=len(y),errors=int(y.sum()),maxgradient=res,hash=sha(canonical(models[name])))
 old=json.loads((base.old.S/'seal.json').read_bytes());ids=[]
 for ds,seq in old['packets'].items():
    for j,s in seq.items():
       b=(base.old.S/ds/f'{j}.json').read_bytes();assert sha(b)==s;ids.append(json.loads(b)['px'])
 assert len(set(ids))==128
 put(S/'models.json',canonical(models));put(S/'sources.json',canonical(sorted(ids)));seal=dict(source=d,models=sha((S/'models.json').read_bytes()),photos=sha((S/'sources.json').read_bytes()),code=code());put(S/'fit.json',canonical(seal));put(O/'fit.json',canonical(seal));print('fixed training',[(k,v['n'],v['errors'])for k,v in d.items()])
if __name__=='__main__':main()
