"""Fit two small heads with identical recipes. No evaluation data or loss used for selection."""
from common import (LAB,SEED,I_SHA,V8_SHA,HERE,sha,sig,save,read,fixed,chain,load_split,code,
                    environment,require,image)
from network import ChangeHead, Extractor, target, initialize, training_loss
import math
import time
from collections import Counter
import numpy as np
import torch

EPOCHS = 18
BATCH = 8


def valid(cars):
    ids = [a[4] for a in cars]
    return len(ids)==len(set(ids)) and all(isinstance(k,int) and k>0 for k in ids)


def bank(roster,labels):
    ids = sorted(int(k) for k in labels)
    where = {k:i for i,k in enumerate(ids)}
    require(set(ids)=={k for pair in roster['train'] for k in pair}, 'wrong training set')
    model = Extractor()
    expected = 220*68*120*2*len(ids)
    require(torch.cuda.mem_get_info()[0] > expected+(1800<<20), 'insufficient free graphics memory')
    all_feats = torch.empty((len(ids),220,68,120),device='cuda',dtype=torch.float16)
    digests = []
    start = time.perf_counter()
    for i,k in enumerate(ids):
        _,frame = image(roster['frames'][str(k)])
        require(frame.shape==(720,1280,3), 'training dimensions')
        x,_ = model(frame)
        digests.append(sig(x.contiguous().cpu().numpy()))
        all_feats[i].copy_(x)
        if (i+1)%200==0:
            print('train features',i+1,len(ids),round(time.perf_counter()-start,1),flush=True)
    del model
    counters = Counter()
    pairs = []
    goals = torch.empty((2,len(roster['train']),7,68,120),device='cuda',dtype=torch.float16)
    for u,v in roster['train']:
        if not all(valid(labels[str(k)]['cars']) for k in (u,v)):
            counters['invalid_pair']+=1
            continue
        for t,(a,b) in enumerate([(u,v),(v,u)]):
            y,(n,collisions) = target(labels[str(a)],labels[str(b)],(720,1280),(68,120))
            goals[t,len(pairs)].copy_(torch.from_numpy(y))
            counters['centers'] += n-collisions
            counters['arrivals'] += int(y[1].sum())
            counters['cell_collision']+=collisions
        pairs.append([where[u],where[v]])
    counters['pairs']=len(pairs)
    torch.cuda.synchronize()
    print('training only',counters,flush=True)
    return all_feats,torch.tensor(pairs,device='cuda'),goals,dict(
        codes=code(),count=dict(counters),feature_hash=chain(digests),extract=I_SHA,base=V8_SHA,
        labels=sha(LAB/'train-labels-private.json'),split=sha(LAB/'split.json'),env=environment(),
        seed=SEED,epochs=EPOCHS,batch=BATCH,recipe='AdamW-bf16-0.002-cosine')


def load_head(key):
    meta = read(LAB/(key+'-fit.json'))
    spec = meta['config']
    require(spec['codes']==code() and spec['split']==sha(LAB/'split.json') and meta['head']==key,
            'fit changed')
    head = ChangeHead()
    head.load_state_dict(torch.load(fixed(LAB/(key+'.pt'),meta['weights']),
                                  weights_only=True,map_location='cpu'), strict=True)
    return head.cuda().half().eval()


def fit(key,features,pairs,goals,config):
    torch.manual_seed(SEED)
    n = len(pairs)
    head = ChangeHead().cuda().train()
    optim = torch.optim.AdamW(head.parameters(),lr=.002,weight_decay=.01,fused=True)
    total = EPOCHS*math.ceil(n/BATCH)
    checkpoint = LAB/(key+'-checkpoint.pt')
    done = LAB/(key+'-fit.json')
    history = []
    if done.exists():
        require(read(done)['config']==config, 'run changed')
        load_head(key)
        return
    if checkpoint.exists():
        state = torch.load(checkpoint,weights_only=True,map_location='cuda')
        require(state['config']==config and state['head']==key, 'incompatible checkpoint')
        head.load_state_dict(state['net'])
        optim.load_state_dict(state['optim'])
        history=state['history']
    start=time.perf_counter()
    for e in range(len(history),EPOCHS):
        side = e%2
        idx = np.random.default_rng([SEED,e]).permutation(n)
        metrics=[]
        for j in range(0,n,BATCH):
            step = e*math.ceil(n/BATCH)+j//BATCH
            p = step/(total-1)
            lr = .002*min(1.,(step+1)/(total*.05))*(.1+.45*(1+math.cos(math.pi*p)))
            for g in optim.param_groups:
                g['lr']=lr
            b = torch.tensor(idx[j:j+BATCH],device='cuda')
            link = pairs[b]
            now = features[link[:,1-side]]
            before = features[link[:,side]] if key=='T' else now
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                logits = head(before.bfloat16(),now.bfloat16())
            loss,parts = training_loss(logits,goals[side,b])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(),10,error_if_nonfinite=True)
            optim.step()
            metrics.append(torch.cat((loss.detach()[None],norm[None],parts)))
        stats = torch.stack(metrics).cpu().numpy()
        require(np.isfinite(stats).all(),'training diverged')
        record = dict(epoch=e+1,updates=len(stats),end_lr=lr,max_norm=float(stats[:,1].max()),
                      mean_loss=float(stats[:,0].mean()),components=stats[:,2:].mean(0).tolist())
        history.append(record)
        temp = LAB/(key+'-checkpoint.next')
        torch.save(dict(net=head.state_dict(),optim=optim.state_dict(),config=config,
                        head=key,history=history),temp)
        temp.replace(checkpoint)
        print(key,e+1,'loss',round(record['mean_loss'],4),'sec',round(time.perf_counter()-start,2),
              flush=True)
    dst = LAB/(key+'.pt')
    if not dst.exists():
        temp=LAB/(key+'-weights.next')
        torch.save({k:v.detach().cpu() for k,v in head.state_dict().items()},temp)
        temp.rename(dst)
    comparison=torch.load(dst,weights_only=True,map_location='cpu')
    require(all(torch.equal(v.cpu(),comparison[k]) for k,v in head.state_dict().items()), 'weight check')
    meta = dict(head=key,config=config,history=history,weights=sha(dst),
                parameters=sum(v.numel() for v in head.parameters()))
    save(done,meta,True)
    print('sealed',key,meta['parameters'],meta['weights'],flush=True)


if __name__=='__main__':
    initialize()
    loadout = bank(load_split(),read(LAB/'train-labels-private.json'))
    for name in ('S','T'):
        fit(name,*loadout)
    print('peak training allocation MiB',round(torch.cuda.max_memory_allocated()/2**20,2))
