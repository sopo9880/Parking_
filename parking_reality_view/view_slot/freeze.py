from pathlib import Path
import os,sys
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'stable_landmark'))
from sl_io import cohorts,image,SRC,RAW,sha,put,canonical
from slot import *
S=Path(os.environ['LOCALAPPDATA'])/'ParkingViewSlot20261218';BANKS=(('cam2','cam4','cam6'),('cam3','cam5','cam7'))
def main():
 cv2.setNumThreads(1);rows,co=cohorts();file=SRC/'public-private.bin';assert sha(file)==RAW['public'][0];fs={};a={};res=[];mins=[];gamma=np.rint(255*(np.arange(256)/255)**1.6).astype(np.uint8)
 with file.open('rb') as fh:
    for g,(tr,te,_) in co.items():
        for n in tr+te:
            a[n]=image(fh,rows[n]);fs[n]=describe(a[n]);assert len(fs[n][0])==192 and len(fs[n][1])==384
 for bank in BANKS:
    ref=[np.asarray([[fs[n][k] for n in co[g][0]] for g in bank]) for k in range(2)];m=[train(z) for z in ref];mins.append(m);ls=[]
    def add(stage,truth,q):ls.append([stage,truth,decide(ref,m,q)])
    for g,(tr,te,_) in co.items():
        truth=bank.index(g) if g in bank else -1;stage='known' if truth>=0 else 'other_lot' if g=='ufpr05' else 'other_view'
        for n in te:add(stage,truth,fs[n]);
        if truth<0:continue
        for n in te:add('gamma',truth,describe(cv2.LUT(a[n],gamma)))
        for n in tr:add('replay',truth,fs[n]);
        nxt=bank[(truth+1)%3]
        for n,n2 in zip(te,co[nxt][1]):
            u=a[n].copy();v=cv2.resize(a[n2],u.shape[::-1],interpolation=cv2.INTER_AREA);mid=u.shape[1]//2;u[:,mid:]=v[:,mid:];add('mixture',-1,describe(u))
    res.append(ls)
 put(S/'frozen.json',canonical(dict(banks=res,thresholds=mins)));put(S/'seal.json',canonical(dict(raw=sha(S/'frozen.json'),code={n:sha(P/n) for n in ('PROTOCOL_ko.md','slot.py','freeze.py')})));print('sealed',list(map(len,res)),flush=True)
if __name__=='__main__':main()

