from bca_io import *
from corroborate import *
def main():
 check(LAB);file=D/'frozen.json';assert sha(file)==(D/'seal.txt').read_text();flags=json.loads(file.read_bytes());summary={};trios={};panels={};losses=[];d2=[];shiftpass=[];f1diff=[];drop={};gtseq={}
 with zipfile.ZipFile(LAB) as z:
  rows=[]
  for c in range(6):
   got=readsource(c)[121:];temp=[]
   for j,bb in enumerate(got):
    assert len(flags[c][j])==len(bb);gg=buses(z,c,j+122);nn=[b for b,a in zip(bb,flags[c][j]) if a];temp.append([bool(gg),bool(bb),bool(nn),any(iou(b,g)>=.5 for b in bb for g in gg),any(iou(b,g)>=.5 for b in nn for g in gg)])
   arr=np.asarray(temp,bool).T;rows.append(arr);panels[str(c)]=dict(zip(['gt','raw','novel','raw_localized','novel_localized'],map(int,arr.sum(axis=1))))
  for group in (0,1):
   v=np.array(rows[group*3:group*3+3]);truth=tally(v[:,0,:],1);tr={};pos=np.where(truth)[0].tolist();gtseq[str(group)]=dict(positive_indexes=len(pos),runs=sum(j-1 not in pos for j in pos))
   for tag,si,votes,loc in [('A',1,1,3),('B',1,2,3),('C',2,1,4),('D',2,2,4)]:
    a=tally(v[:,si,:],votes);s=stats(a,truth);n=v[:,loc,:].astype(int).sum(axis=0);s.update(local0=int(np.sum(a&(n==0))),local1=int(np.sum(a&(n==1))),local2plus=int(np.sum(a&(n>=2))));tr[tag]=s;summary.setdefault(tag,Counter()).update(s)
   trios[str(group)]=tr;d=tr['D'];f1diff.append(f1(d)-f1(tr['C']))
   null=[stats(shifted(v[:,2,:],k),truth)['tp'] for k in range(1,121)];q=float(np.percentile(null,95));shiftpass.append(d['tp']>q);d2.append(dict(group=group,q95=q,minimum=min(null),maximum=max(null),histogram=dict(Counter(null))))
   for i in range(3):
    subset=np.delete(v[:,2,:],i,axis=0);s=[stats(tally(subset,k),truth) for k in (1,2)];drop[str(i+3*group)]=dict(one=s[0],both=s[1]);losses.append(d['tp']>0 and s[1]['tp']>=.8*d['tp'])
 s=summary['D'];b=summary['B'];crit=[s['tp']>=.90*(s['tp']+s['fn']),b['fp']>0 and s['fp']<=.5*b['fp'],s['tp']>0 and s['local2plus']>=.85*s['tp'],float(np.mean(f1diff))>=.02,all(shiftpass),all(losses)]
 result=dict(seal=sha(file),criteria=crit,totals=summary,by_trio=trios,panel=panels,index_support=gtseq,disconnected=drop,nulls=d2,macro_f1_delta=float(np.mean(f1diff)));dump(O/'results.json',result);print(crit,summary,d2,losses)
if __name__=='__main__':main()

