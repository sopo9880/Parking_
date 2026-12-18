from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;BASE=Path(os.environ['LOCALAPPDATA']);ST=Path(os.environ.get('RCC01_STORE',BASE/'ParkingResolutionChangeControl20261218'));OUT=ROOT/'reports/resolution-change-control'
sys.path.insert(0,str(ROOT/'vehicle_masks'));from data import source
from bridge import picture_list
from change import changes,drift
def sha(x):return hashlib.sha256(x).hexdigest()
def rd(x):return json.loads(x.read_bytes())
def put(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);f=p.with_suffix('.tmp');f.write_bytes((json.dumps(v,sort_keys=True,separators=(',',':'))+'\n').encode());os.replace(f,p)
def main():
 sr=BASE/'ParkingScreenScaleTransfer20261218';mr=BASE/'ParkingMirrorCompute20261218';pr=BASE/'ParkingPanelChoice20261218';_,rows=source('site')
 rr=(pr/'routes.json').read_bytes();assert sha(rr)==rd(pr/'seal.json')['routes'];routes=json.loads(rr)['field'];ss=rd(sr/'seal.json');ii=[i for i,r in enumerate(rows)if r['review_key'] or (r['tick'] is not None and r['tick']>=3000)];hs=dict(zip(ii,ss['records'],strict=True));gr=sorted([i for i in ii if rows[i]['tick'] is not None],key=lambda i:rows[i]['tick']);o=[];h=[]
 for i in gr:
    raw=(sr/'predictions'/(str(i)+'.json')).read_bytes();assert sha(raw)==hs[i];v=json.loads(raw);assert not v['review'];o.append(v['counts']['O']);h.append(v['counts']['H'])
 assert len(o)==len(routes)==94
 field={a:[changes([v[k] for v in o],[v[k] for v in h],[z[a]==k for z in routes]) for k in range(3)] for a in 'RS'}
 # Use source image metadata only. For public raw counts, an existing official rectangular evaluation zone is needed.
 # Seal the two model boxes and split before scoring. The scorer will apply the same published zone to both methods.
 ms=rd(mr/'seal.json');pub={}
 for ds in ['pucpr','ufpr04']:
    rr=picture_list(ds);out=[]
    for j in range(96):
        rr0=rr[(2*j+1)*len(rr)//192];raw=(mr/ds/(str(j)+'.json')).read_bytes();assert sha(raw)==ms['records'][ds][j];x=json.loads(raw);assert x['key']==rr0['id'];out.append(dict(key=x['key'],group=rr0['date'],zone=rr0.get('annotationsRectangle'),o=x['box']['O'],h=x['box']['H']))
    pub[ds]=out
 d=dict(field=field,public=pub);put(ST/'obs.json',d);put(ST/'seal.json',dict(records=sha((ST/'obs.json').read_bytes()),code={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','freeze.py','change.py')}));print('frozen field R/S / public raw model responses, no human counts accessed')
if __name__=='__main__':main()
