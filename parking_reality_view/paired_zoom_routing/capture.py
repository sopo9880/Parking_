from pz_context import *
from routing import route
def main():
    from single import Single
    import torch
    net=Single(False);cv2.setNumThreads(1);torch.set_num_threads(2);C.mkdir(exist_ok=True);out={};calls=0
    for co in PIN:
        ss,pr,key=source(co);out[co]={}
        for g,rows in ss.items():
            im={r['id']:r for r in all_images(g)};group=[]
            for r,states in zip(rows,pr[g],strict=True):
                ims=[];old=[]
                for k,sha0,px,st in zip(r['id'],r['sha'],r['pixel'],states,strict=True):
                    h,x,frame=read(im[k]);assert h==sha0 and x==px;ims.append(frame);old.append(boxes(st[key]))
                gr=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in ims];t,scores=route(*gr);q=FIX[g];opts={};df=gr[1].astype(np.int16)-gr[0].astype(np.int16)
                for k in sorted(set((q,t))):
                    core,win=cores(gr[0].shape)[k];l,top,rr,b=win;extra=[]
                    for pic,base in zip(ims,old):
                        crop=np.ascontiguousarray(pic[top:b,l:rr])
                        with torch.inference_mode():det,_=net.detect(crop,'Y')
                        calls+=1;extra.append(screened(undo(det,core,win,False),base).tolist())
                    opts[str(k)]=extra
                arms={}
                for arm,k in [('H',None),('P',q),('T',t)]:
                    both=old if k is None else [np.vstack([base,boxes(add)]) for base,add in zip(old,opts[str(k)])]
                    seen=set(match(both[0],both[1]).values());issued=[j for j,bx in enumerate(both[1]) if j not in seen and visual(df,bx)[0]]
                    arms[arm]=issued
                group.append(dict(P=q,T=t,scores=scores,extra=opts,arms=arms))
            print(co,g,len(group),'cumulative crop calls',calls,flush=True);out[co][g]=group
    dump(C/'pack.json',dict(calls=calls,cohorts=out));print('sealed',sha((C/'pack.json').read_bytes()))
if __name__=='__main__':main()

