from common import *
def main():
    from single import Single
    import torch
    torch.set_num_threads(2);cv2.setNumThreads(1);net=Single(False);plan=json.loads((C/'pairs.json').read_bytes());F,idx=inputs();packet={}
    for g,pairs in plan.items():
        z=F[g];old=[r for r in idx if r['source']==g];B=np.asarray(z['anchors']);trained=prep(g,z,old,picture_list(g),set(range(len(B))));im={r['id']:r for r in all_images(g)};record=[]
        for pair in pairs:
            v=[]
            for h,p,k in zip(pair['sha'],pair['pixel'],pair['id'],strict=True):
                a,b,frame=read(im[k]);assert (h,p)==(a,b);gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                with torch.inference_mode():boxes,_=net.detect(frame,'H')
                hit={i for i,_ in observe(boxes/[1280,720,1280,720],B)}
                apps=[corroborate(feature(gray,b),trained[i]) for i,b in enumerate(B)]
                v.append(dict(states=[decide(i in hit,app[0]) for i,app in enumerate(apps)],bb=boxes.tolist(),dist=[d for _,d in apps]))
            record.append(v)
        packet[g]=record;print(g,len(pairs)*2,'originals',flush=True)
    dump(C/'pred.json',dict(sites=packet,plan=sha((C/'pairs.json').read_bytes())));print('prediction seal',sha((C/'pred.json').read_bytes()))
if __name__=='__main__':main()

