"""Stream causally through an unchanged detector. Re-evaluate only the last head on common features."""
from settings_local import (BASE,STORE,Usage,env,sha,hashes,read,checked,save,np,cv,pixel_id,pixels,encode)
from scale_predict import detector,files,rows
from scale_freeze import LOCK as PARENT,verify as check_parent
from direct import YOLO_PARAMS,validate
from capture import inventory
from collections import deque,Counter
from hashlib import sha256
from time import perf_counter
import sys
import argparse
import json

ROOT=STORE/'temporal-stream'
ARMS=('A','B_NMS','I')
SCOPES=('site','epfl')
MODES=('S','U','W')
LOCK=ROOT/'seal.json'
CODE=('TEMPORAL_ko.md','temporal.py','direct.py','scale_predict.py','capture.py','settings_local.py',
      '../view_witness/site_run.py','../overlap_evidence/anchors.py')


def stream_video(sr,frames,stamps):
    import re
    import subprocess
    # FFmpeg 9 reads the filter from disk. A list of 2484 frame numbers exceeds CreateProcess limits.
    filter_file=ROOT/'schedule-private.txt'
    chain=f"select='{sr.expression(frames)}',hwdownload,format=p010le,showinfo,format=bgr24"
    filter_file.write_text(chain,encoding='ascii')
    command=['ffmpeg','-nostdin','-v','info','-hwaccel','cuda','-hwaccel_output_format','cuda',
          '-i',str(sr.base.source()),'-map','0:v:0','-an','-sn','-dn','-/vf',str(filter_file),
          '-fps_mode','passthrough','-f','rawvideo','-pix_fmt','bgr24','pipe:1']
    log=ROOT/'decode-balanced-private.log'
    with log.open('wb') as f,subprocess.Popen(command,stdout=subprocess.PIPE,stderr=f) as pipe:
        try:
            size=1920*1080*3
            for index in frames:
                data=pipe.stdout.read(size)
                if len(data)!=size:raise OSError('Incomplete frame, see local log')
                yield index,np.frombuffer(data,np.uint8).reshape(1080,1920,3)
            if pipe.stdout.read(1) or pipe.wait():
                raise OSError('Unexpected frame or decoder failure')
        finally:
            if pipe.poll() is None:pipe.kill()
    txt=log.read_text('utf8',errors='replace')
    first,second=map(int,re.search(r'config in time_base:\s*(\d+)/(\d+)',txt).groups())
    rows=re.findall(r'n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:',txt)
    if len(rows)!=len(frames) or any(int(n)!=i or abs(int(q)*first/second-stamps[frames[i]])>1.e-6
                                    for i,(n,q) in enumerate(rows)):
        raise ValueError('Decoded PTS mismatch')


def site():
    sys.path.insert(1,str(BASE/'view_witness'))
    import site_run as sr
    sr.LAB=ROOT
    pts=sr.check_source(video=True)
    clock={int(np.searchsorted(pts,t/2+1e-8,side='right'))-1:t for t in range(2461)}
    assert len(clock)==2461 and min(clock)>=0
    by_key={int(z['key']):z for z in inventory('site')}
    for k,z in by_key.items():
        if z['tick'] is not None:assert z['tick']==clock[k]*5
    plan=sorted(set(clock)|set(by_key))
    assert len(plan)==2484
    mats=sr.exact.projection(sr.read(sr.base.GRID)['monitor_grid']['grid_xy'],1920,1080)
    assert len(mats)==3 and tuple(sr.exact.SIZE)==(864,486)
    for i,raw in stream_video(sr,plan,pts):
        images=[cv.warpPerspective(raw,h,(864,486)) for h in mats]
        if i in by_key:
            assert [pixel_id(p) for p in images]==by_key[i]['pixel']
            assert pts[i]==by_key[i]['pts']
        if i in clock:assert 0<=clock[i]/2+1e-8-pts[i]<.05
        yield str(i),'triple',clock.get(i),float(pts[i]),images


def epfl():
    last=None
    with files('public')[0].open('rb') as stream:
        for z in inventory('public'):
            if z['source']!='epfl':continue
            cam,frame=z['key'].split('/')
            idx=int(frame)
            assert idx==122 if last is None or last[0]!=cam else idx==last[1]+1
            last=(cam,idx)
            stream.seek(z['offset'])
            im=pixels(stream.read(z['length']))
            assert pixel_id(im)==z['pixel']
            yield z['key'],cam,idx,idx,[im]


def merge(now,earlier,displacement=None):
    """Pyramid levels [N,C,H,W]. Flow uses current-to-source displacement in pixels of its grid."""
    import torch
    from torch.nn import functional as F
    if not earlier:return list(now)
    out=[]
    assert len(earlier)<=2
    for level,a in enumerate(now):
        b,c,h,w=a.shape
        past=torch.cat([x[level] for x in earlier],0).float()
        if displacement is None:
            y=(a.float()+past.reshape(len(earlier),b,c,h,w).sum(0))/(1+len(earlier))
        else:
            fh,fw=displacement.shape[1:3]
            assert displacement.shape==(len(earlier)*b,fh,fw,2)
            yy,xx=torch.meshgrid(torch.arange(h,device=a.device),torch.arange(w,device=a.device),indexing='ij')
            origin=torch.stack(((xx+.5)*2/w-1,(yy+.5)*2/h-1),dim=-1)
            d=F.interpolate(displacement.permute(0,3,1,2),size=(h,w),mode='bilinear',align_corners=False)
            grid=origin+torch.stack((2*d[:,0]/fw,2*d[:,1]/fh),dim=-1)
            support=torch.ones((len(earlier)*b,1,h,w),device=a.device,dtype=past.dtype)
            sample=F.grid_sample(torch.cat((past,support),1),grid,mode='bilinear',
                                 padding_mode='zeros',align_corners=False)
            sums=sample.reshape(len(earlier),b,c+1,h,w).sum(0)
            y=(a.float()+sums[:,:c])/(1+sums[:,c:])
        out.append(y.to(a.dtype))
    return out


def paths(m,source):
    return (ROOT/(m+'-'+source+'-private.jsonl'),ROOT/(m+'-'+source+'-seal.json'))


def restore(m,source):
    file,stamp=paths(m,source)
    info=read(stamp)
    assert info['parent']==sha(PARENT) and info['code']==hashes(*CODE)
    assert (info['arm'],info['source'])==(m,source)
    checked(file,info['outputs'])
    return info


def records(m,source):
    restore(m,source)
    with paths(m,source)[0].open('rb') as f:
        for line in f:yield json.loads(line)


class Window:
    def __init__(self):
        self.scene=None
        self.q=deque(maxlen=2)
        self.last=None

    def before(self,scene,t):
        if scene!=self.scene:
            self.q.clear()
            self.scene=scene
            self.last=None
        assert self.last is None or t>self.last
        self.last=t
        assert all(u<t for u,_,_ in self.q)
        return list(self.q)

    def push(self,t,tick,x,gray):
        assert t==self.last
        if tick is not None:self.q.append((t,x,gray))


def run(m,source,model,spec):
    import torch
    from torch.nn import functional as F
    file,stamp=paths(m,source)
    if stamp.exists():
        restore(m,source)
        return
    n=3 if source=='site' else 1
    shape=(486,864,3) if n==3 else (288,360,3)
    warm=[np.zeros(shape,dtype=np.uint8)]*n
    def predict(images):
        return model.predict(images if n>1 else images[0],classes=spec['classes'],**YOLO_PARAMS)
    for _ in range(4):predict(warm)
    predictor=model.predictor
    assert predictor.model.fp16 and not predictor.model.end2end
    model_layers=predictor.model.model.model
    head=model_layers[-1]
    assert not head.training
    state={}
    def first(module,args):state['pixels']=args[0]
    def before_head(module,args):state['features']=tuple(args[0])
    handles=[model_layers[0].register_forward_pre_hook(first),head.register_forward_pre_hook(before_head)]
    def pack(out):
        arrays=[r.boxes.data.cpu().numpy().astype(float) for r in out]
        assert len(arrays)==n
        if n==1: arrays=[a[a[:,5]==spec['classes'][0]] for a in arrays]
        for v in arrays:validate(v,shape[1::-1])
        return arrays
    def project(features,x,images):
        extra=head.forward(list(features))
        return pack(predictor.postprocess(extra,x,images))
    def measure(fn):
        torch.cuda.synchronize()
        t=perf_counter()
        res=fn()
        torch.cuda.synchronize()
        return res,(perf_counter()-t)*1000
    stream=site() if n==3 else epfl()
    prev={v['key']:v for v in rows(m,'site' if n==3 else 'public') if v['source']==source}
    assert len(prev)==(166 if n==3 else 726)
    timeline=Window()
    dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    usage=Usage()
    times=[]
    digest=sha256()
    control=Counter()
    partial=file.with_suffix('.writing')
    with partial.open('w',encoding='utf8',newline='\n') as f:
        for j,(key,scene,tick,t,images) in enumerate(stream):
            digest.update(encode([key,scene,tick,t,[pixel_id(x) for x in images]]).encode())
            hist=timeline.before(scene,t)
            state.clear()
            raw,t0=measure(lambda:pack(predict(images)))
            if key in prev:
                assert encode(raw)==encode(prev[key]['det']),('S does not reproduce original direct prediction',source,j)
                control['baseline_panels']+=n
            x=state['pixels']
            current=state['features']
            assert len(current)==3 and x.size(0)==n
            if not hist:
                assert encode(raw)==encode(project(current,x,images))
                control['stream_starts']+=1
            older=[l for _,l,_ in hist]
            def simple():return project(merge(current,older),x,images)
            def aligned():
                # Exactly the letterboxed input used in this call, RGB on the GPU.
                rgb=F.avg_pool2d(x.float(),4).permute(0,2,3,1)
                gray=((.299*rgb[:,:,:,0]+.587*rgb[:,:,:,1]+.114*rgb[:,:,:,2])*255)
                gray=gray.round().to(torch.uint8).cpu().numpy()
                if not hist:return raw,gray
                xy=np.stack([dis.calc(a,b,None) for _,_,context in hist for a,b in zip(gray,context,strict=True)])
                assert np.isfinite(xy).all()
                features=merge(current,older,torch.as_tensor(xy,device=x.device))
                return project(features,x,images),gray
            naive,t1=measure(simple) if hist else (raw,0.)
            (warped,gray),t2=measure(aligned)
            timeline.push(t,tick,current,gray)
            if len(hist)==2:times.append((t0,t1,t2))
            if j%10==0:usage.sample()
            if j%250==0:print(m,source,j,flush=True)
            f.write(encode(dict(key=key,grid=tick,t=t,scene=scene,past=[u for u,_,_ in hist],
                                S=raw,U=naive,W=warped))+'\n')
    for hook in handles:hook.remove()
    assert control['baseline_panels']==len(prev)*n and control['stream_starts']==(1 if n==3 else 6)
    assert j+1==(2484 if n==3 else 726)
    cost=usage.finish()
    cost['n_full_history']=len(times)
    cost['median_ms_s_u_extra_w_extra']=np.median(times,axis=0)
    cost['p95_ms_s_u_extra_w_extra']=np.percentile(times,95,axis=0)
    cost['summary']='Common backbone and original S forward; U and W are incremental head costs including feature merge'
    partial.replace(file)
    proof=dict(arm=m,source=source,parent=sha(PARENT),code=hashes(*CODE),model_sha=spec['sha'],
               frames=j+1,inputs=digest.hexdigest(),outputs=sha(file),versions=env(),hardware=cost,check=control)
    print('Sealed',m,source,save(stamp,proof,True),flush=True)


def seal():
    check_parent()
    locks={}
    for s in SCOPES:
        locks[s]={m:restore(m,s) for m in ARMS}
        assert len({v['inputs'] for v in locks[s].values()})==1
    if LOCK.exists():
        assert read(LOCK)==locks
        return sha(LOCK)
    return save(LOCK,locks,True)


if __name__=='__main__':
    import torch
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=(*ARMS,'seal'))
    m=p.parse_args().mode
    ROOT.mkdir(exist_ok=True,parents=True)
    if m=='seal':
        print(seal())
    else:
        check_parent()
        torch.set_num_threads(2)
        with torch.inference_mode():
            model,spec=detector(m)
            for s in SCOPES:run(m,s,model,spec)
