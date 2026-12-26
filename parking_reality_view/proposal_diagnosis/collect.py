"""Execute all samples without reading any human targets or prior scores."""
from time import perf_counter as now
import sys
import hashlib
import psutil
import supply as io
from supply import (np,cv,read,write,sha,fixed,BATCH,PLAN,LENGTHS,SEALED,FRESH,
                    parents,select,inputs,block,read_block,put,current)
from compare import policy
from propose import Detector,SETTINGS,SIDE,torch,CATEGORIES
import torchvision


def versions():
    return dict(torch=torch.__version__,vision=torchvision.__version__,cuda=torch.version.cuda,
                python=sys.version.split()[0],numpy=np.__version__,opencv=cv.__version__,
                gpu=torch.cuda.get_device_name(),precision='float32',train=False)


def warmup(model):
    p={'b':[[0.,0.,85.,205.,.5,2]],'m':[]}
    im=np.zeros((486,864,3),np.uint8)
    for tag in SIDE:
        v=model(tag,im,{'SN':p,'H':p})
        assert not v['b'] and (tag=='N' or len(v['conditioned'])==2)


def previous():
    from capture import Wide,Sensor
    from rules import decide
    large=Wide()
    small={k:Sensor(k) for k in ('SE','SN')}
    def run(im):
        p={k:small[k](im) if k in small else large(k,im,False) for k in io.ive.BASE}
        return p,decide(p,im.shape[:2])
    return run


def main():
    assert not SEALED.exists(),'Already sealed'
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.30)
    start=now()
    refs=parents()
    fixed(io.LAB/'raw.bgr',refs[0].prep['R'])
    select()
    fixed(FRESH,'e30df7b8716363f01fec936cab782c3fe656c86cf7ba0bbc958e3e5a39e3d818')
    write(PLAN,dict(files=current(),pins=io.PINS,weight=io.WEIGHT_SHA,more=sha(FRESH),
               lengths=LENGTHS,options=SETTINGS,classes=CATEGORIES,shapes=SIDE,environment=versions()))
    h=sha(PLAN)
    print('plan',h,'elapsed',round(now()-start,1),flush=True)
    model=Detector()
    warmup(model)
    torch.cuda.reset_peak_memory_stats()
    initial=sum(block(k,j)[1].exists() for k,n in LENGTHS.items()for j in range(0,n,BATCH))
    print('restored',initial,'blocks',flush=True)
    pins={}
    last=start
    for kind,n in LENGTHS.items():
        t0=now()
        pins[kind]=[]
        stream=iter(inputs(kind,refs))
        prior=None
        for j in range(0,n,BATCH):
            _,pin=block(kind,j)
            saved=read_block(kind,j,h) if pin.is_file() else []
            records=[]
            for i in range(j,min(n,j+BATCH)):
                key,frames,batch,hw=next(stream)
                if saved:
                    assert saved[i-j]['key']==key
                    assert [hashlib.sha256(im).hexdigest() for im in frames]==[x['pixel']for x in saved[i-j]['views']]
                    continue
                views=[]
                for cam,(im,(p,d)) in enumerate(zip(frames,batch,strict=True)):
                    assert im.shape==(*hw,3) and im.dtype==np.uint8
                    r=dict(pixel=hashlib.sha256(im).hexdigest())
                    if kind=='new':
                        if prior is None:
                            prior=previous()
                        p,d=prior(im)
                        r.update(p=p,d=d)
                    for tag in ('NT' if (cam+i)%2==0 else 'TN'):
                        r[tag]=model(tag,im,p)
                        if kind in ('public','strips','cut','new','road') and i%80==0:
                            r[tag]['audit']=model.verify_stock(im,tag,r[tag])
                    begin=now()
                    r['result']=policy(p,d,r['T'],hw)
                    r['ms']=(now()-begin)*1000
                    assert hashlib.sha256(im).hexdigest()==r['pixel']
                    views.append(r)
                records.append(dict(key=key,i=i,hw=hw,views=views))
            if not saved:
                put(kind,j,h,records)
            pins[kind].append(sha(pin))
            if now()-last>60 or j+BATCH>=n:
                print(kind,min(j+BATCH,n),n,'stage s',round(now()-t0,1),'total',round(now()-start,1),flush=True)
                last=now()
        assert next(stream,None) is None
    stats=dict(started_from_blocks=initial,wall_last_process_s=now()-start,alloc=torch.cuda.max_memory_allocated(),
               reserved=torch.cuda.max_memory_reserved(),peak_working_set=psutil.Process().memory_info().peak_wset)
    write(SEALED,dict(plan=h,parts=pins,run=stats))
    print('sealed',sha(SEALED),stats,flush=True)


if __name__=='__main__':
    main()
