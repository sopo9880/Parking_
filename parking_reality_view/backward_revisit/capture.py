from br_context import *
from revisit import sample,window,iou
def main():
    from single import Single
    import torch
    torch.set_num_threads(2);cv2.setNumThreads(1);net=Single(False);C.mkdir(exist_ok=True);old=prior();out={};calls=0
    for co in PIN:
        rs,pr,field=source(co);out[co]={}
        for g,rows in rs.items():
            im={v['id']:v for v in all_images(g)};recs=[]
            for no,(r,st,z) in enumerate(zip(rows,pr[g],old[co][g],strict=True)):
                resume=C/(co+"-"+g+"-"+str(no)+".json")
                if resume.is_file():
                    cached=json.loads(resume.read_bytes());assert cached['ids']==r['id'];record=cached['record'];recs.append(record);calls+=2*len(record);continue
                aft=allbox(st,z,field);ids=sample(z['arms']['T'],co,g,r['id'][1]);pic=[]
                if ids:
                    for k,h,p in zip(r['id'],r['sha'],r['pixel'],strict=True):
                        a,b,img=read(im[k]);assert (a,b)==(h,p);pic.append(img)
                record={}
                for i in ids:
                    roi=window(aft[i],pic[0].shape);l,t,rr,b=roi;v=[]
                    for img in pic:
                        with torch.inference_mode():det,_=net.detect(np.ascontiguousarray(img[t:b,l:rr]),'Y')
                        native=det+[l,t,l,t];best=max((iou(aft[i],d) for d in native),default=0.);v.append(dict(boxes=native.tolist(),best=float(best),positive=bool(best>=.5)));calls+=1
                    record[str(i)]=dict(window=roi,ends=v)
                dump(resume,dict(ids=r['id'],record=record));recs.append(record)
            out[co][g]=recs;print(co,g,len(recs),'crop calls',calls,flush=True)
    dump(C/'crops.json',dict(sites=out,calls=calls));print('sealed',sha((C/'crops.json').read_bytes()))
if __name__=='__main__':main()

