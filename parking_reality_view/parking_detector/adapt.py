"""Supervised PKLot adaptation, one pass per variant. No field/validation loss or checkpoint search."""
from settings_local import (V8,V8_SHA,STUDY,ROOT,SEED,EPOCHS,BATCH,HEIGHT,WIDTH,
                            Usage,sha,hashes,env,read,save,checked,cv,np,pixels,pixel_id)
from pklot import load,SPLIT_LOCK
from collections import Counter
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import math
import time
import argparse


def prepare_example(row, method, epoch, index):
    assert row['split']=='train' and row['source'] in ('pucpr','ufpr04')
    r=np.random.default_rng([SEED,epoch,index])
    flip,degrade,focus=r.random(3)
    raw=(ROOT/row['filename']).read_bytes()
    assert sha256(raw).hexdigest()==row['sha']
    image=pixels(raw)
    assert pixel_id(image)==row['pixel']
    boxes=np.array(row['boxes'],np.float32).reshape(-1,4)
    left,top,w,h=row['rect']
    flags=Counter(images=1)
    if method=='F' and focus<1/3 and len(boxes)>1:
        area=(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])
        take=r.choice(np.argsort(area)[:len(boxes)//2])
        center=(boxes[take,:2]+boxes[take,2:])/2
        scale=r.uniform(.50,.85)
        zw,zh=round(w*scale),round(h*scale)
        left=int(np.clip(round(center[0]-zw/2),left,left+w-zw))
        top=int(np.clip(round(center[1]-zh/2),top,top+h-zh))
        w,h=zw,zh
        flags['zoom']=1
    image=image[top:top+h,left:left+w]
    boxes-=np.array([left,top,left,top])
    area=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
    boxes=np.clip(boxes,0,np.array([w,h,w,h],np.float32))
    wh=boxes[:,2:]-boxes[:,:2]
    keep=(wh.min(1)>=2)&(wh.prod(1)>=.25*area)
    boxes=boxes[keep]
    if flip<.5:
        flags['flip']=1
        image=cv.flip(image,1)
        boxes[:,[0,2]]=w-boxes[:,[2,0]]
    if method in ('E','F') and degrade<.5:
        # Separate source of randomness, identical E/F disturbance schedule even after zoom.
        rng=np.random.default_rng([SEED,epoch,index,127])
        sw=int(rng.choice([480,640,864]))
        k=min(1.,sw/w)
        image=cv.resize(image,(round(w*k),round(h*k)),interpolation=cv.INTER_AREA)
        lut=np.clip(255*(np.arange(256)/255)**rng.uniform(.8,1.25),0,255).astype(np.uint8)
        ok,buf=cv.imencode('.jpg',cv.LUT(image,lut),[cv.IMWRITE_JPEG_QUALITY,int(rng.integers(50,86))])
        assert ok
        image=pixels(buf)
        flags['degrade']=1
    s=min(WIDTH/w,HEIGHT/h)
    nw,nh=round(w*s),round(h*s)
    dx,dy=(WIDTH-nw)//2,(HEIGHT-nh)//2
    dest=np.full((HEIGHT,WIDTH,3),114,np.uint8)
    dest[dy:dy+nh,dx:dx+nw]=cv.resize(image,(nw,nh),interpolation=cv.INTER_LINEAR)[:,:,::-1]
    boxes=boxes.reshape(-1,2,2)*[nw/w,nh/h]+[dx,dy]
    norm=np.concatenate([boxes.mean(1),boxes[:,1]-boxes[:,0]],axis=1)/[WIDTH,HEIGHT,WIDTH,HEIGHT]
    assert np.isfinite(norm).all() and (norm>=0).all() and (norm<=1).all()
    flags['boxes']=len(boxes)
    return dest,norm.astype(np.float32),flags


def batches(rows, method, epoch):
    idx=np.random.default_rng([SEED,epoch]).permutation(len(rows))
    assert len(rows)%BATCH==0
    with ThreadPoolExecutor(max_workers=3) as pool:
        def schedule(i):
            return [pool.submit(prepare_example,rows[k],method,epoch,int(k)) for k in idx[i:i+BATCH]]
        next_batch=schedule(0)
        for i in range(BATCH,len(rows)+1,BATCH):
            parts=next_batch
            if i<len(rows):
                next_batch=schedule(i)
            imgs,labels,counts=zip(*(f.result() for f in parts))
            indices=np.repeat(np.arange(len(labels)),list(map(len,labels)))
            yield np.stack(imgs),np.concatenate(labels),indices,sum(counts,Counter())


def single_class():
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.cfg import get_cfg
    src=YOLO(str(checked(V8,V8_SHA))).model.float()
    assert src.names[2]=='car'
    net=DetectionModel(deepcopy(src.yaml),nc=1,verbose=False)
    state=src.state_dict()
    replaced=[]
    for name,target in net.state_dict().items():
        old=state[name]
        if old.shape!=target.shape:
            assert '.cv3.' in name and old.shape[0]==80 and old[2:3].shape==target.shape
            state[name]=old[2:3].clone()
            replaced.append(name)
    assert len(replaced)==6 and len(src.model)==23
    net.load_state_dict(state,strict=True)
    net.names={0:'vehicle'}
    net.args=get_cfg()
    net.task='detect'
    return net


def init():
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    assert torch.cuda.is_bf16_supported()
    net=single_class().to('cuda').train()
    net.model[:10].requires_grad_(False).eval()
    assert not net.model[-1].dfl.conv.weight.requires_grad
    trainable=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(trainable,lr=.00015,weight_decay=.01,fused=True)
    return net,opt,trainable


def optimize(net,opt,params,part,step,total):
    import torch
    images,boxes,idx,_=part
    warm=max(1,round(.05*total))
    lr=.00015*(step+1)/warm if step<warm else .000015+.000135*(
        1+math.cos(math.pi*(step-warm)/(total-1-warm)))/2
    for g in opt.param_groups:
        g['lr']=lr
    batch={'img':torch.as_tensor(images,device='cuda').permute(0,3,1,2).float().div_(255),
           'batch_idx':torch.as_tensor(idx,device='cuda'),'bboxes':torch.as_tensor(boxes,device='cuda'),
           'cls':torch.zeros((len(idx),1),device='cuda')}
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        pred=net(batch['img'])
    # Keep dense target assignment, coordinates and the original detection loss in float32.
    cast={k: v.float() if torch.is_tensor(v) else v for k,v in pred.items()}
    loss,_=net.loss(batch,preds=cast)
    loss=loss.sum()/len(images)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True)
    opt.step()
    v=loss.detach().item()
    if not math.isfinite(v):
        raise FloatingPointError('Non-finite training loss')
    return [v,norm.item(),lr]


def fit(method,dry=False):
    import torch
    dest=STUDY/method
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for r in load()[0] if r['split']=='train']
    assert len(rows)==768
    total=EPOCHS*len(rows)//BATCH
    lock=dict(code=hashes('adapt.py','settings_local.py','pklot.py','PROTOCOL_ko.md'),base=V8_SHA,
              seed=SEED,variant=method,epochs=EPOCHS,batch=BATCH,shape=[HEIGHT,WIDTH],
              inputs=sha(SPLIT_LOCK),versions=env(),optimizer='AdamW',amp='bf16',total_steps=total)
    final=dest/'result.json'
    weight=dest/'weights.pt'
    if final.exists() and not dry:
        done=read(final)
        assert lock==done['config']
        checked(weight,done['sha'])
        print('Verified training',method)
        return
    net,opt,params=init()
    nparams=sum(p.numel() for p in params)
    checkpoint=dest/'resume.pt'
    epochs=[]
    if checkpoint.exists() and not dry:
        snap=torch.load(checkpoint,weights_only=True,map_location='cuda')
        assert lock==snap['config']
        net.load_state_dict(snap['net'])
        opt.load_state_dict(snap['optimizer'])
        epochs=snap['epochs']
        del snap
    print('Start',method,len(epochs),nparams,flush=True)
    for epoch in range(len(epochs),EPOCHS):
        usage=Usage()
        batch_results=[]
        counts=Counter()
        for j,batch in enumerate(batches(rows,method,epoch)):
            step=epoch*len(rows)//BATCH+j
            loss=optimize(net,opt,params,batch,step,total)
            batch_results.append(loss)
            counts.update(batch[-1])
            if j%8==0:usage.sample()
            if (j+1)%32==0 or j==0:
                print(method,step+1,total,'loss',round(loss[0],4),'epoch sec',round(time.perf_counter()-usage.start,2),flush=True)
            if dry and j>=2:
                print('Dry batches',counts,usage.finish())
                return
        costs=usage.finish()
        epochs.append(dict(epoch=epoch+1,train_loss=float(np.mean(batch_results,0)[0]),
                           grad_norm_max=float(np.max(batch_results,0)[1]),lr_end=batch_results[-1][2],
                           counts=dict(counts),cost=costs))
        tmp=dest/'resume.writing'
        torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),config=lock,epochs=epochs),tmp)
        tmp.replace(checkpoint)
        save(dest/'progress.json',epochs,True)
    state={k:v.detach().half().cpu() if torch.is_floating_point(v) else v.cpu() for k,v in net.state_dict().items()}
    torch.save(state,weight)
    save(final,dict(config=lock,epochs=epochs,parameters_trainable=nparams,sha=sha(weight)),True)
    print('Finished',method,sha(weight),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=['D','E','F'])
    parser.add_argument('--dry',action='store_true')
    opt=parser.parse_args()
    fit(opt.method,opt.dry)
