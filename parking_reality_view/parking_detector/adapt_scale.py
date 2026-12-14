"""Post-main controlled fits. Freeze all features except the specified scale or vary the training crops."""
from settings_local import (STORE,STUDY,V8_SHA,SEED,BATCH,EPOCHS,WIDTH,HEIGHT,Usage,
                            checked,hashes,env,read,save,sha,np)
from adapt import init, optimize, prepare_example, batches
from pklot import load,SPLIT_LOCK
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import argparse

METHODS2=('G','H','I')
VERSIONS=('SCALE_ko.md','settings_local.py','pklot.py','adapt.py','adapt_scale.py')


def zoom(row,epoch,k):
    """Sample a target *in the training photograph*, then keep every eligible car in the selected context."""
    rng=np.random.default_rng([SEED,epoch,k,512])
    if rng.random()>=1/3 or not row['boxes']:
        return row
    x,y,w,h=row['rect']
    a,b,u,v=row['boxes'][int(rng.integers(0,len(row['boxes'])))]
    target=rng.uniform(112,224)
    scale=np.sqrt((u-a)*(v-b))/target
    nw=int(min(w,max(32,round(WIDTH*scale),u-a)))
    nh=int(min(h,max(32,round(HEIGHT*scale),v-b)))
    left=int(np.clip(round((u+a)/2-nw*rng.uniform(.35,.65)),x,x+w-nw))
    top=int(np.clip(round((v+b)/2-nh*rng.uniform(.35,.65)),y,y+h-nh))
    return dict(row,rect=[left,top,nw,nh])


def reframe(epoch,rows,k):
    k=int(k)
    r=zoom(rows[k],epoch,k)
    image,y,count=prepare_example(r,'E',epoch,k)
    count['target_crop']=int(r is not rows[k])
    return image,y,count


def packets(rows,epoch,method):
    if method!='I':
        yield from batches(rows,'E',epoch)
        return
    sequence=np.random.default_rng([SEED,epoch]).permutation(len(rows))
    with ThreadPoolExecutor(max_workers=3) as workers:
        for idx in sequence.reshape(-1,BATCH):
            ims,boxes,c=zip(*workers.map(partial(reframe,epoch,rows),idx))
            yield np.stack(ims),np.concatenate(boxes),np.repeat(np.arange(len(idx)),list(map(len,boxes))),sum(c,Counter())


def training_model(m):
    import torch
    net,opt,train=init()
    if m!='I':
        net.requires_grad_(False).eval()
        head=net.model[-1]
        assert head.stride.tolist()==[8,16,32]
        head.training=True  # return dense logits. All unselected batch statistics remain frozen.
        head.cv3[0].requires_grad_(True).train()
        if m=='H':
            head.cv2[0].requires_grad_(True).train()
        train=[p for p in net.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(train,lr=.00015,weight_decay=.01,fused=True)
        assert all(not p.requires_grad or name.startswith(('model.22.cv3.0.','model.22.cv2.0.'))
                   for name,p in net.named_parameters())
    return net,opt,train


def select(m,net):
    if m=='I':return net.state_dict()
    keys=['model.22.cv3.0.']+(['model.22.cv2.0.'] if m=='H' else [])
    return {name:v for name,v in net.state_dict().items() if name.startswith(tuple(keys))}


def train(m):
    import torch
    dest=STUDY/m
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for r in load()[0] if r['split']=='train']
    assert len(rows)==768
    config=dict(variant=m,code=hashes(*VERSIONS),base=V8_SHA,inputs=sha(SPLIT_LOCK),
                seed=SEED,batch=BATCH,epochs=EPOCHS,shape=[HEIGHT,WIDTH],versions=env(),
                amp='bf16',optimizer='AdamW',total_steps=len(rows)*EPOCHS//BATCH)
    result=dest/'result.json'
    path=dest/'weights.pt'
    if result.exists():
        assert read(result)['config']==config
        checked(path,read(result)['sha'])
        return
    net,opt,params=training_model(m)
    prev=dest/'checkpoint.pt'
    snap=dest/'checkpoint.writing'
    epochs=[]
    if prev.exists():
        last=torch.load(prev,map_location='cuda',weights_only=True)
        assert last['config_sha']==sha(dest/'run.json') and config==read(dest/'run.json')
        net.load_state_dict(last['net'])
        opt.load_state_dict(last['optimizer'])
        epochs=last['epochs']
        del last
    else:
        save(dest/'run.json',config)
    print('Start',m,'epoch',len(epochs),'trainable',sum(p.numel() for p in params),flush=True)
    for epoch in range(len(epochs),EPOCHS):
        usage=Usage()
        counts=Counter()
        losses=[]
        for j,part in enumerate(packets(rows,epoch,m)):
            idx=epoch*len(rows)//BATCH+j
            v=optimize(net,opt,params,part,idx,config['total_steps'])
            losses.append(v)
            counts.update(part[-1])
            dims=part[1][:,2:]*[WIDTH,HEIGHT]
            size=np.sqrt(dims.prod(axis=1))*864/WIDTH
            counts['small']+=int((size<32).sum())
            counts['large']+=int((size>=96).sum())
            if j%8==0:usage.sample()
            if j==0 or (j+1)%48==0:print(m,idx+1,'loss',round(v[0],4),flush=True)
        rec=dict(epoch=epoch+1,cost=usage.finish(),counts=dict(counts),train_loss=float(np.mean(losses,0)[0]),
                 lr_end=losses[-1][2],grad_norm_max=float(np.max(losses,0)[1]))
        epochs.append(rec)
        save(dest/'progress.json',epochs)
        # JSON roundtrip strips NumPy scalar types in resource records for weights_only loading.
        torch.save(dict(config_sha=sha(dest/'run.json'),net=net.state_dict(),optimizer=opt.state_dict(),
                        epochs=read(dest/'progress.json')),snap)
        snap.replace(prev)
    selected=select(m,net)
    torch.save({k:(v.detach().half().cpu() if torch.is_floating_point(v) else v.cpu())
               for k,v in selected.items()},path)
    save(result,dict(config=config,epochs=epochs,parameters_trainable=sum(p.numel() for p in params),
                     sha=sha(path),bytes=path.stat().st_size),True)
    print('Finished',m,sha(path),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=METHODS2)
    train(p.parse_args().method)
