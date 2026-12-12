"""Audit disagreements geometrically. No change to the detector, tracker or labels."""
from collections import Counter
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from transfer import ROOT,dump
from crop import TICKS,xy,links,reference,overlap,METHODS


def inspect(outputs,win):
    full={int(t):np.array(rows).reshape(-1,6) for t,rows in outputs['full'].items()}
    summaries={}
    for idx,key in enumerate(METHODS[:3]):
        counts=Counter()
        unmatched_ticks=set()
        bins=Counter()
        per_window=Counter()
        matched_by_period=[]
        for j,t in enumerate(TICKS):
            x,y=xy(win[j,idx])
            p=np.array(outputs[key][str(t)]).reshape(-1,6)
            b=full[t]
            moving=reference(full[t-10],b)
            # Use same global assignment as in crop.py. Track unpaired crop columns.
            area=lambda a:np.prod(a[:,2:4]-a[:,:2],axis=1)
            sect=overlap(b,p)
            iou=sect/np.maximum(area(b)[:,None]+area(p)-sect,1.e-6)
            valid=(iou>=.5)&(b[:,None,5]==p[:,5])
            ri,ci=linear_sum_assignment(-(len(b)+1+iou)*valid)
            unmatched=np.ones(len(p),bool)
            unmatched[ci[valid[ri,ci]]]=False
            left=p[unmatched]
            counts['unmatched']+=len(left)
            counts['at_no_reference_motion']+=len(left) if not len(moving) else 0
            matched_by_period.append((len(moving),int(links(b,p)[moving].sum())))
            if not len(left):continue
            unmatched_ticks.add(t)
            same=(b[:,None,5]==left[:,5])
            counts['contained_by_reference']+=int(((sect[:,unmatched]>=.8*area(left))&same).any(0).sum())
            boundary=(np.minimum(left[:,:2]-[x,y],[x+288,y+146]-left[:,2:4])<=3).any(1)
            counts['edge_3px']+=int(boundary.sum())
            clipped=b.copy()
            clipped[:,:4]=np.clip(b[:,:4],[x,y,x,y],[x+288,y+146,x+288,y+146])
            clipped=clipped[area(clipped)>0]
            counts['newly_matched_after_clipping_reference']+=int(links(clipped,left).sum())
            bins.update(tuple(point) for point in np.floor((left[:,:2]+left[:,2:4])/[96,97.2]).astype(int))
            per_window[win[j,idx]]+=len(left)
        period=np.array(matched_by_period)
        summaries[key]=dict(**counts,ticks_with_unmatched=len(unmatched_ticks),
            most_frequent_cell=int(max(bins.values(),default=0)),
            max_contribution_one_roi=int(max(per_window.values(),default=0)),
            event_integrity=dict(blocks_with_motion=int(sum(a[:,0].sum()>0 for a in np.array_split(period,10))),
                totals=period.sum(0)))
    return summaries


if __name__=='__main__':
    summaries=inspect(json.loads((ROOT/'crop-local.json').read_bytes()),np.load(ROOT/'roi-local.npy'))
    dump('crop_audit.json',summaries)
    print(summaries)
