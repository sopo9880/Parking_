"""Local GPU inference without ground truth. Atomic blocks can be resumed with the same inputs."""
import hashlib
import json
import sys
from time import perf_counter as clock
import psutil
from records import (np,cv,vm,LAB,STORE,CACHE,HW,N,MHP,XMODEL,BASE,BLOCK,SOURCES,code,priors,
                     kit,strip_ids,visible,sha,read,write,fixed,part,open_part,put,finish)
from lab import public_rows,panel_cache,media_files,logged_pairs
from sensor import YOLO,Capture,Sensor,torch,ultralytics,masks


class Wide:
    def __init__(self):
        self.y=YOLO(str(fixed(*XMODEL)))
        head=self.y.model.model[-1]
        assert self.y.task=='segment' and self.y.model.yaml.get('end2end') and hasattr(head,'one2one_cv2')
        self.y.model.end2end=True
        assert self.y.model.end2end
        assert [self.y.names[i] for i in [2,3,5,7]]==['car','motorcycle','bus','truck']
        self.params=dict(conf=.25,iou=.60,classes=[2,3,5,7],device=0,batch=1,
                         quantize=16,rect=True,verbose=False,save=False,nms=False,retina_masks=True)
        self.shape=None
        def hook(_,args):
            self.shape=list(args[0].shape)
        self.hook=self.y.model.model[0].register_forward_pre_hook(hook)
        for a in ('X','H','X'):
            self(a,np.zeros((*HW,3),np.uint8),False)

    @torch.inference_mode()
    def __call__(self,a,im,check):
        size={'X':960,'H':1536}[a]
        start=clock()
        self.shape=None
        result=self.y.predict(im,predictor=Capture,imgsz=size,**self.params)
        p=self.y.predictor
        assert p.model.fp16 and p.model.end2end and p.args.nms is False
        assert self.shape[:2]==[1,3] and max(self.shape[2:])==size
        if im.shape[:2]==HW:
            assert self.shape==[1,3,(544 if a=='X' else 864),size],self.shape
        assert len(result)==1
        rows=result[0].boxes.data.cpu().tolist()
        assert all(0<=b[0]<b[2]<=im.shape[1] and 0<=b[1]<b[3]<=im.shape[0]
                   and b[4]>=.25 and b[5] in (2,3,5,7) for b in rows)
        p.results=None
        raw=p.raw
        p.raw=None
        torch.cuda.synchronize()
        mid=clock()
        fragments,nbytes=masks(raw,rows,im.shape[:2],check)
        torch.cuda.synchronize()
        return dict(b=rows,m=fragments,bytes=nbytes,ms=[(mid-start)*1000,(clock()-mid)*1000])


def sources(source,photos,sub,site,road):
    if source=='R':
        pixels=panel_cache()
        for i in range(N):
            yield i,list(pixels[i].copy())
    elif source=='P':
        for i,images in logged_pairs(media_files()):
            if i%20==0:
                yield i,images
    elif source=='road':
        for i,path in enumerate(road):
            im=cv.imread(str(path))
            assert im is not None
            yield i,[im]
    else:
        field=source=='points'
        rows=site if field else photos
        kind='site' if field else 'public'
        with (STORE/(kind+'-private.bin')).open('rb') as f:
            for k in (sub if source=='strips' else range(len(rows))):
                images=list(vm.fetch(f,rows[k]))
                if source=='strips':
                    img=images[0].copy()
                    img[:,~visible(img.shape[1])]=114
                    images=[img]
                yield k,images


def main():
    if (CACHE/'capture.json').exists():
        raise SystemExit('Already sealed')
    begin=clock()
    prior=priors()
    fixed(LAB/'raw.bgr',prior.prep['R'])
    photos=public_rows()
    site=[r for r in vm.source('site')[1] if r['review_key']]
    sub=strip_ids(photos)
    road=kit()
    lengths=dict(R=N,P=124,points=len(site),public=len(photos),strips=len(sub),road=len(road))
    assert len(site)==42 and tuple(lengths)==SOURCES
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    assert ultralytics.__version__=='8.4.191'
    xm=Wide()
    sm={a:Sensor(a) for a in ('SE','SN')}
    env=dict(python=sys.version.split()[0],torch=str(torch.__version__),opencv=cv.__version__,
             numpy=np.__version__,ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name())
    assert all(prior.plan['versions'][k]==env[k] for k in ('opencv','numpy','torch','ultralytics'))
    assert all(prior.plan['params'][k]==sm[k].params for k in sm)
    plan_file=CACHE/'capture-plan.json'
    write(plan_file,dict(code=code(),prior=MHP,weights=XMODEL[1],anchor=vm.WEIGHTS['Y'][1],
          road=[sha(p) for p in road],widths=dict(X=960,H=1536),settings=xm.params,
          versions=env,lengths=lengths,sub=sub))
    plan=sha(plan_file)
    print('frozen plan',plan,lengths,flush=True)
    torch.cuda.reset_peak_memory_stats()
    for source,n in lengths.items():
        start=clock()
        stream=sources(source,photos,sub,site,road)
        which=('X','H') if source not in ('strips','road') else BASE
        for offset in range(0,n,BLOCK):
            resumed=part('capture',source,offset)[1].is_file()
            if resumed:
                with open_part('capture',source,offset,plan).open('rb') as f:
                    previous=list(map(json.loads,f))
                assert len(previous)==min(n-offset,BLOCK)
            rows=[]
            for i in range(offset,min(n,offset+BLOCK)):
                key,images=next(stream)
                assert key==(i*20 if source=='P' else sub[i] if source=='strips' else i)
                if resumed:
                    v=previous[i-offset]
                    assert v['key']==key and v['i']==i
                    continue
                hw=images[0].shape[:2]
                assert all(im.shape==(*hw,3) for im in images)
                v=dict(i=i,key=key,hw=hw,models={})
                for b in range(len(which)):
                    k=which[(b+i)%len(which)]
                    checked=source in ('public','strips') and i%20==0
                    v['models'][k]=[sm[k](im,checked) if k in sm else xm(k,im,checked) for im in images]
                rows.append(v)
            if not resumed:
                put('capture',source,offset,plan,rows)
            if offset%200==0 or offset+BLOCK>=n:
                print(source,min(n,offset+BLOCK),n,'elapsed_s',round(clock()-start,2),flush=True)
        assert next(stream,None) is None
    finish('capture',plan,lengths,dict(wall_last_process_s=clock()-begin,
          torch_alloc=torch.cuda.max_memory_allocated(),torch_reserved=torch.cuda.max_memory_reserved(),
          peak_working_set=psutil.Process().memory_info().peak_wset))


if __name__=='__main__':
    main()
