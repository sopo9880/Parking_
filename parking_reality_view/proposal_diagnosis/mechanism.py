"""Post-score forensic check only. No new predictions enter any score or counting policy."""
from collections import Counter,defaultdict
import sys
import supply as io
from supply import np,sha,OUT,decode,NAMES
from compare import g
from panel_eval import boxes,prior
from verify_pd import preflight
from evaluate_pd import export


def overlap(c,pack,hw):
    # Upper bound on the count reduction attainable by collapsing every
    # connected overlap component to one. Do not interpret as vehicle truth.
    labels=np.array([int(b[5])for b in pack['b']])
    b=boxes(pack)
    q=[g.blob(m,hw)for m in pack['m']]
    bmat=g.bb(b,b)>.60
    mmat=g.overlaps(q,q)>.60
    c['total']+=len(q)
    c['frames']+=1
    for k in (2,3,5,7):
        c['class_'+str(k)]+=int((labels==k).sum())
    for k,edge in [('box',bmat),('mask',mmat),('either',bmat|mmat)]:
        pairs=np.argwhere(np.triu(edge,1))
        c[k+'_pairs']+=len(pairs)
        c[k+'_different_class']+=sum(int(labels[i]!=labels[j])for i,j in pairs)
        from scipy.sparse.csgraph import connected_components
        if len(q):
            clusters=connected_components(edge,directed=False,return_labels=False)
            c[k+'_max_reduction']+=len(q)-clusters
        c[k+'_affected_times']+=int(bool(len(pairs)))


def trace(state,step,x,net,images,p,hooks,log):
    from propose import torch,ops,CATEGORIES,resize_boxes,encode
    _,anchor,history=state
    old=history[step]['D']
    ref=np.array(anchor[:4])[None]
    ctr=.5*(ref[0,:2]+ref[0,2:])
    area=(ref[0,2:]-ref[0,:2]).prod()
    parent=np.array(old,float).reshape(-1,6)[:,:4]
    parent=parent[(parent[:,:2]<=ctr).all(1)&(parent[:,2:]>=ctr).all(1)&
                  ((parent[:,2:]-parent[:,:2]).prod(axis=1)>=1.5*area)]
    hw=tuple(images.shape[:2])
    v=net('T',images,p)
    old=x['T']
    log['trials']+=1
    if not all(v[k]==old[k]for k in ('rpn','raw','shape','b','m','conditioned')):
        log['excluded_nonidentical']+=1
        return
    log['bit_identical']+=1
    size=tuple(v['shape'])
    prop=hooks['rp']
    logits,reg=hooks['reg']
    r=decode(v['rpn'],5).astype(float)
    near=g.bb(r[:,:4],ref)[:,0]>=.50
    assert len(near)==len(prop[0])
    log['nearby_proposals']+=int(near.sum())
    log['times_with_proposal']+=int(near.any())
    # Negative spatial control, same size at regular positions. No assumptions on actual occupancy.
    dx,dy=ref[0,2:]-ref[0,:2]
    grid=np.array([[a,b,a+dx,b+dy]for a in np.linspace(0,hw[1]-dx,17)for b in np.linspace(0,hw[0]-dy,9)])
    loc=g.bb(r[:,:4],grid)>=.5
    log['probe_positions']+=len(grid)
    log['probe_rpn']+=int(loc.any(0).sum())
    log['probe_with_score']+=int(loc[r[:,4]>.25].any(0).sum())
    top=logits.argmax(1).cpu().numpy()
    log['near_background_first']+=int((top[near]==0).sum())
    log['near_vehicle_first']+=int(np.isin(top[near],CATEGORIES).sum())
    pred=logits.softmax(-1)[:,net.labels]
    ii,jj=torch.where(pred>.25)
    decoded=net.net.roi_heads.box_coder.decode(reg,prop)
    b=ops.clip_boxes_to_image(decoded[ii,net.labels[jj]],size)
    valid=ops.remove_small_boxes(b,1e-2)
    out=resize_boxes(b[valid],size,hw).cpu().numpy()
    assert encode(out)==v['raw']
    sel=np.flatnonzero(near[ii[valid].cpu().numpy()])
    log['frames_vehicle_score']+=int(np.any(near & (r[:,4]>.25)))
    log['frames_traceable']+=int(len(sel)>0)
    if not len(sel):
        return
    q=out[sel].astype(float)
    small=(g.bb(q,ref)>=.35).any(1)
    big=(g.bb(q,parent)>=.35).any(1)
    retained=(g.bb(q,boxes(old))>=.50).any(1)
    log.update(vehicle_hypotheses=len(sel),small=int(small.sum()),parent=int(big.sum()),
               near_native=int(retained.sum()),both_large_and_native=int((retained&big).sum()),
               frames_parent=int(big.any()),frames_native=int(retained.any()))


def main():
    preflight()
    refs=io.parents()
    from propose import torch,Detector
    from collect import warmup
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.30)
    det=Detector()
    warmup(det)
    info=prior.tww_data()
    hooks={}
    def rp(_m,_i,o):
        hooks['rp']=o[0]
    def reg(_m,_i,o):
        hooks['reg']=o
    handles=[det.net.rpn.register_forward_hook(rp),det.net.roi_heads.box_predictor.register_forward_hook(reg)]
    out=defaultdict(lambda:defaultdict(Counter))
    diag=Counter()
    truth=prior.old.historical()[0]
    with torch.inference_mode():
        for i,key,hw,batch in io.rows('R',refs,True):
            for j,(p,d,x,im) in enumerate(batch):
                for a in 'NT':
                    c=out[NAMES[j]][a]
                    overlap(c,x[a],hw)
                    c['reference_total']+=int(truth[i,j])
                if j==0 and i>=72:
                    trace(info,i,x,det,im,p,hooks,diag)
    for hook in handles:
        hook.remove()
    assert diag['trials']==52
    if diag['bit_identical']==52:
        assert diag['frames_vehicle_score']==7 and diag['times_with_proposal']==52
    export(OUT/'mechanism.json',dict(metrics=sha(OUT/'metrics.json'),conditional_trace=diag,
                                   detected_overlap=out))
    print('Post-score trace completed. Exact replays:',diag['bit_identical'],'of',diag['trials'])


if __name__=='__main__':
    main()
