from context_io import *
def main():
    import importlib.util
    from single import Single
    import torch
    # Only source IDs/hashes are passed to inference; the event/control coordinates are never read here.
    src=json.loads((C/'source.json').read_bytes());F,idx=inputs();records={};net=Single(False);torch.set_num_threads(2);cv2.setNumThreads(1)
    for g,rows in src.items():
        z=F[g];B=np.array(z['anchors']);ix=[r for r in idx if r['source']==g];profile=prep(g,z,ix,picture_list(g),set(range(len(B))));im={r['id']:r for r in all_images(g)};out=[]
        for r in rows:
            ends=[]
            for k,hs,ps in zip(r['id'],r['sha'],r['pixel'],strict=True):
                h,p,frame=read(im[k]);assert (h,p)==(hs,ps)
                with torch.inference_mode():boxes,_=net.detect(frame,'H')
                hit={i for i,_ in observe(boxes/[1280,720,1280,720],B)};gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
                vd=[corroborate(feature(gray,b),profile[i]) for i,b in enumerate(B)]
                ends.append(dict(states=[decide(i in hit,b) for i,(b,d) in enumerate(vd)],dist=[d for b,d in vd],boxes=boxes.tolist()))
            out.append(ends)
        records[g]=out;print(g,len(out),'blind pairs',flush=True)
    dump(C/'blind.json',dict(source=sha((C/'source.json').read_bytes()),sites=records));print('sealed blind',sha((C/'blind.json').read_bytes()))
if __name__=='__main__':main()

