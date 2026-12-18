from run import *
def main():
 s=rd(O/'seal.json');assert sh(S/'pred.json')==s['h'];pp=rd(S/'pred.json');assert pp['code']==code()
 raw=np.loadtxt(F,usecols=range(7));slot={};bad=set()
 for cam,j,t,x,y,w,h in raw:
    if w<=0 or h<=0:continue
    key=(int(cam),int(j),int(t));box=(x,y,w,h)
    if key in slot and slot[key]!=box:bad.add((int(cam),int(j)))
    slot[key]=box
 rec,gold=data();ref={i:(cam,t,end)for i,cam,t,end in rec};all_pos=set();all_ids=set();pool=Counter();per={}
 for ts,preds in pp['cases'].items():
    a,b=events(rec,tuple(map(int,ts)),330,600);group=Counter();base={k:Counter(n=0,pos=0,tp=0,pred=0)for k in ARMS}
    for i,opts,ans in preds:
       cam,when,_=ref[i];g=gold[i];lags=[when-v for j,c,v in b if c!=cam and g==gold[j]and v<when];lag=min(lags)if lags else float('inf');key='short'if lag<=12 else'medium'if lag<=30 else'long'if lag<=60 else'later'if lags else'none';group[key]+=1
       if key=='short':all_pos.add(i);all_ids.add(g)
       best=[j for j in opts if gold[j]==g];winners={j for j in best if ref[j][2]==max(ref[m][2]for m in best)}
       assert bool(winners)==(key=='short')
       if (cam,g)in bad or any((ref[j][0],gold[j])in bad for j in opts):continue
       for k,pr in ans.items():base[k].update(n=1,pos=int(bool(winners)),tp=int(pr in winners),pred=int(pr is not None))
    per[ts]=dict(interval=group,clean=base);pool.update(group)
 d=dict(per=per,pooled=pool,unique_short_target_events=len(all_pos),unique_short_vehicle_ids=len(all_ids),ambiguous_cam_ids=len(bad));wr(O/'diagnostic.json',d);print({k:v for k,v in d.items()if k!='per'})
if __name__=='__main__':main()
