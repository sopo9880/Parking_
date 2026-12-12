from core import *

def build(name):
    cap=cv.VideoCapture(str(source/(name+'.mp4')))
    boxes=load(source/(name+'-boxes.json'))
    result={}
    maps=[]
    for first,last in [(0,1180),(1300,2459)]:
        hits=np.zeros(xx.shape,np.int32)
        mean=np.zeros((*xx.shape,3),np.float32)
        best=np.full(xx.shape,np.inf)
        bg=np.zeros_like(mean,np.uint8)
        hits_occ=np.zeros_like(hits)
        for turn in range(2):
            cap.set(cv.CAP_PROP_POS_FRAMES,first)
            prev=None
            for j in range(first,last+1):
                ok,im=cap.read()
                assert ok
                im=cv.resize(im,(480,270),interpolation=cv.INTER_AREA)
                gray=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
                visible=np.ones_like(gray)
                for x,y,r,b in boxes[j]:
                    cv.rectangle(visible,(x-3,y-3),(r+3,b+3),0,-1)
                if turn==0: hits_occ+=(visible==0)
                motion=cv.absdiff(gray,prev) if prev is not None else np.zeros_like(gray)
                prev=gray
                clean=(visible>0)&(gray>38)&(gray<238)&(cv.blur(motion,(5,5))<9)
                if not turn:
                    hits+=clean
                    cv.accumulate(im,mean,mask=clean.astype(np.uint8))
                else:
                    score=cv.cvtColor(cv.absdiff(im,center),cv.COLOR_BGR2GRAY).astype(float)+motion
                    take=clean&(score<best)
                    cv.copyTo(im,take.astype(np.uint8),bg)
                    best[take]=score[take]
            center=(mean/np.maximum(hits[...,None],1)).astype(np.uint8)
        bg[hits<5]=0
        maps.append((bg,hits>=5,hits_occ/(last-first+1)))
    cap.release()
    early,e,occ=maps[0]
    late,l,end=maps[1]
    both=e&l
    result.update(prefix=e.mean(),later=l.mean(),newly_visible=(l&~e).mean(),common=both.mean())
    cv.imwrite(str(out/(name+'-prefix.png')),early)
    cv.imwrite(str(out/(name+'-later.png')),late)
    # Repeated segmentation from the other archived detector, not treated as labels.
    def votes(phase,a,b):
        m=np.concatenate([np.load(root/'ParkingRealityView78/results'/phase/s/name/'observations.npz')['vehicle_motion']>0 for s in (a,b)])
        return m.mean(0)
    before=votes('dev','dev1','dev2')
    after=votes('validation','val1','val2')
    delta=cv.absdiff(early,late).mean(2)
    light=abs(early.mean(2)-late.mean(2))
    for key,mask in dict(common_pixels=both,previously_covered=both&(occ>.5)&(end<.1)&(after<.1),
                         stationary_risk=both&(before>.8),illumination_risk=both&(light>25)&(delta-light<3)).items():
        result[key]=dict(n=int(mask.sum()),mae_rgb=delta[mask].mean() if mask.any() else None)
    result['permanent_risk_pixels']=int((e&(before>.8)&(after>.8)).sum())
    result['newly_exposed_after_vehicle']=int((~e&l&(occ>.5)&(end<.1)&(after<.1)).sum())
    return result

if __name__=='__main__':
    result={}
    for name in views:
        result[name]=build(name)
        print(name,result[name],flush=True)
    save('background.json',result)
