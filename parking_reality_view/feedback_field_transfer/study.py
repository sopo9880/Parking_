from pathlib import Path
import sys,os,json,hashlib
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent;ROOT=P.parent;OUT=ROOT/'reports/feedback-field-transfer';BASE=Path(os.environ['LOCALAPPDATA']);ST=BASE/'ParkingFeedbackFieldTransfer01'
sys.path.insert(0,str(ROOT/'panel_resolution_choice'));import freeze as pr
from freeze import load,source,LAB,open_packet,sha
from data import fetch,cv2,np,WEIGHTS,fixed
sys.path.insert(0,str(ROOT/'premium_feedback_route'));from policy import choose,replay
sys.path.insert(0,str(ROOT/'batch_isolation'));from bis_match import matches
sys.path.insert(0,str(ROOT/'mirror_compute'));from mirror import match
from pft_stats import calc,join,at
os.environ.update(YOLO_CONFIG_DIR=str(ST/'ultralytics'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='false',ULTRALYTICS_HUB='false')
def rd(p):return json.loads(p.read_bytes())
def wr(p,x):
 b=(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode();p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
 return sha(b)
def code():return {n:sha((P/n).read_bytes())for n in ('study.py','pft_stats.py')}
def sources():
 b,rows=source('site');gr,rv=pr.arrangements(rows);use=sorted(gr+rv);s=load(pr.SST/'seal.json');old={}
 for i,h in zip(use,s['records'],strict=True):
    f=pr.SST/'predictions'/f'{i}.json';assert sha(f.read_bytes())==h;z=rd(f);assert z['pix']==rows[i]['pixel'];old[i]=z['counts']
 r=load(pr.ST/'seal.json');f=pr.ST/'routes.json';assert sha(f.read_bytes())==r['routes'];route=rd(f)
 assert sha((ROOT/'premium_feedback_route/policy.py').read_bytes())==rd(ROOT/'reports/premium-feedback-route/seal.json')['code']['policy.py'];return b,rows,{'field':gr,'review':rv},old,route
def freeze():
 import torch,ultralytics
 from ultralytics import YOLO
 b,rows,seq,old,rr=sources();vm=load(LAB/'lock.json')['site'];h=hashlib.sha256();n=0
 for _,_,_,p in pr.packets(rows,'site'):h.update(bytes.fromhex(sha(p.read_bytes())));n+=1
 assert n==vm['n']==498 and h.hexdigest()==vm['rows']
 torch.set_num_threads(1);cv2.setNumThreads(1);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;assert torch.cuda.is_available()and torch.__version__=='2.11.0+cu128'and ultralytics.__version__=='8.4.191';net=YOLO(str(fixed(*WEIGHTS['Y'])));net.model.end2end=True;rec={}
 with b.open('rb')as f:
    for kind,ix in seq.items():
       states={a:([0]*3,[0]*3)for a in 'DU'};history={a:[]for a in 'DU'};choices={a:[]for a in 'RDUS'}
       for t,i in enumerate(ix):
          row=rows[i];low=[open_packet(i,j,row,LAB/'site'/f'{i:04d}-{j}.json')['boxes']['Y']for j in range(3)];l=[len(x)for x in low];s=pr.choose(low,[(864,486)]*3,t)['S'];assert rr[kind][t]['S']==s and (low if kind=='review'else l)==old[i]['O'];choices['S'].append(s);choices['R'].append(t%3)
          for a in 'DU':
             nn,z=states[a];j=choose(t,nn,z,a);choices[a].append(j)
             if a=='D':v=(len(old[i]['H'][j])if kind=='review'else old[i]['H'][j])-l[j]
             else:
                if kind=='review':high=old[i]['H'][j]
                else:
                   fn=ST/'raw'/f'{t}.json'
                   if not fn.exists():
                      im=list(fetch(f,row))[j]
                      with torch.inference_mode():p=net.predict(im,imgsz=1344,conf=.25,iou=.6,classes=[2,3,5,7],device=0,batch=1,quantize=16,rect=True,verbose=False,save=False,retina_masks=True,nms=False)[0]
                      assert net.predictor.model.fp16;wr(fn,dict(pixel=row['pixel'][j],j=j,boxes=p.boxes.xyxy.cpu().numpy().astype(float).tolist()))
                   raw=rd(fn);assert raw['pixel']==row['pixel'][j]and raw['j']==j;high=raw['boxes'];assert len(high)==old[i]['H'][j]
                x=np.array(low[j],float).reshape(-1,4);y=np.array(high,float).reshape(-1,4);c=len(matches(x,y,.5));assert c==len(match(x,y,.5));v=len(high)-c
             masked=[None]*3;masked[j]=v;history[a].append(masked);nn[j]+=1;z[j]+=v
       for a,hist in history.items():
          for sentinel in (-1272394,999999):assert replay([[sentinel if u is None else u for u in row]for row in hist],a)==choices[a]
       rec[kind]=choices
 hh=wr(ST/'routes.json',dict(code=code(),choices=rec));wr(OUT/'seal.json',dict(code=code(),routes=hh,policy=sha((ROOT/'premium_feedback_route/policy.py').read_bytes()),field=94,review=42,new_forwards=94,vm=vm['rows']));print('sealed 94 and 42 policy allocations',flush=True)
def score():
 b,rows,seq,old,rr=sources();z=rd(OUT/'seal.json');assert sha((ST/'routes.json').read_bytes())==z['routes'] and code()==z['code'];routes=rd(ST/'routes.json')['choices'];raw=(BASE/'ParkingDetectorQuality/field-counts-private.json').read_bytes();assert sha(raw)=='1f58ece03307cb39b58b3a7e855dbc93b031fc240bf14635210cf14a0278d7e1';gt=np.array(json.loads(raw)['truth'],int)[30:];assert gt.shape==(94,3)
 sys.path.insert(0,str(ROOT/'screen_scale_transfer'));from sst_stats import channel,independent
 sys.path.insert(0,str(ROOT/'overlap_evidence'));from points import evaluations,references,archive,assignments
 from scipy.optimize import linear_sum_assignment
 m={};obs={}
 for a in 'ORSDUQ':
    v=[]
    for t,i in enumerate(seq['field']):
       o,h=old[i]['O'],old[i]['H'];slot=at(t,gt[t],o,h)if a=='Q' else -1 if a=='O' else routes['field'][a][t];v.append(join(o,h,slot))
    v=np.array(v);obs[a]=v;c=Counter()
    for g,y in zip(v.T,gt.T):
       q=channel(g,y);assert q==independent(g,y);c.update(q)
    m[a]=dict(**c,joint=int((v==gt).all(1).sum()),positions=None)
 rf=references();cam={p:k for k,v in rf.items()for p in v['all']};ev=defaultdict(list)
 for key,f,t,_,lab,_,_ in evaluations(archive()):ev[str(f)].append((key,t,lab))
 total=0
 for a in 'ORSDU':m[a]['positions']={str(k):0 for k in (12,20,30)}
 for ix,i in enumerate(seq['review']):
    r=rows[i];assert r['key']in ev
    for k,t,lab in ev[r['key']]:
       assert round(float(r['pts']),6)==t
       if lab!='OCCUPIED':continue
       total+=1;ck=cam[k];j=int(ck)-1;ref=rf[ck]['points'];keys=list(ref);pt=np.array(list(ref.values()))
       for a in 'ORSDU':
          sk=-1 if a=='O' else routes['review'][a][ix];bb=np.array(old[i]['H'if sk==j else 'O'][j],float).reshape(-1,4);xy=np.column_stack(((bb[:,0]+bb[:,2])*240/864,bb[:,3]*270/486));dd=np.linalg.norm(pt[:,None]-xy[None,:],axis=2)
          for d in (12,20,30):
             found,_=assignments((bb/[864,486,864,486]).tolist(),ref,'bottom'+str(d));el=dd<=d;l,w=linear_sum_assignment(np.where(el,min(dd.shape)+1-dd/(max(dd.max(initial=0),1)+1),0),maximize=True);chk={keys[ii]for ii,jj in zip(l,w)if el[ii,jj]};assert (k in found)==(k in chk);m[a]['positions'][str(d)]+=int(k in found)
 assert total==45;prior=rd(ROOT/'reports/panel-resolution-choice/measurements.json')['field']
 for a,k in (('O','N'),('R','R'),('S','S'),('Q','Q')):
    for metric in ('ae','joint','false_change'):assert m[a][metric]==prior[k][metric]
    if a!='Q':assert m[a]['positions']['20']==prior[k]['p20']
 v=dict(code=code(),methods=m,positive=total,route_agreement={kind:sum(a==b for a,b in zip(v['D'],v['U']))for kind,v in routes.items()});q=calc(v);wr(OUT/'measurements.json',v);wr(OUT/'summary.json',q);print(q['criteria'],{a:z['ae']for a,z in m.items()},flush=True)
if __name__=='__main__':{'freeze':freeze,'score':score}[sys.argv[1]]()

