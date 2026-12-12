"""Prepare replay metadata locally. This file contains frame coordinates and is never published."""
from pathlib import Path
import time
import json
import numpy as np

from blind import WINDOW, centers
from crop import METHODS, TICKS, reference, xy, links
from transfer import ROOT, checksum, dump


def replay_data():
    result=json.loads((ROOT/'crop.json').read_bytes())
    assert result['decision_hash']==checksum(ROOT/'roi-local.npy')
    guesses=np.load(ROOT/'roi-local.npy')
    output=json.loads((ROOT/'crop-local.json').read_bytes())
    full={int(t):np.array(v).reshape(-1,6) for t,v in output['full'].items()}
    records=[]
    seen=np.zeros((len(TICKS),4),int)
    for row,t in enumerate(TICKS):
        boxes=full[t]
        moving=reference(full[t-10],boxes)
        item=dict(t=t/10,targets=boxes[moving,:4].round(2),choices=[])
        for i,mode in enumerate(METHODS):
            k=mode if i<3 else ('B' if guesses[row,i]==guesses[row,1] else 'C')
            x,y=xy(guesses[row,i])
            pred=np.array(output[k][str(t)]).reshape(-1,6)
            matches=links(boxes,pred)[moving]
            seen[row,i]=int(matches.sum())
            item['choices'].append(dict(roi=[x,y,288,146],matches=matches,boxes=pred[:,:4].round(2)))
        records.append(item)
    # Default replay starts just before the first nonempty reference, no outcome filtering.
    idx=np.flatnonzero([len(r['targets'])>0 for r in records])
    if len(idx)==0:raise ValueError("No reference motion")
    assert list(seen.sum(0))==[result['same_frame'][m]['matched'] for m in METHODS]
    dump('replay-private.json',dict(start=max(0,int(idx[0])-6),records=records,
                                   active=list(map(int,idx))))
    print(len(records),len(idx),'active frames',seen.sum(0).tolist())


if __name__=='__main__':replay_data()
