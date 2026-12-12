"""Retrospective audit of activity already defined in the primary protocol.
No new thresholds. Do not create blind windows, tracks or counts here.
"""
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

from blind import motion, TICKS, WINDOWS, bins
from transfer import CAMERAS, ROOT, checksum, dump, mass_maps


def summarize(asked,has,hit,selected):
    yes=asked&selected
    present=has&selected
    tp=int((yes&present).sum())
    assert not (hit&~has).any()
    return dict(times=int(selected.sum()),requests=int(yes.sum()),movement=int(present.sum()),
                requests_with_motion=tp,requests_without_motion=int((yes&~present).sum()),
                missed_movement=int((present&~yes).sum()),hits_in_window=int((yes&hit).sum()),
                base_rate=present.sum()/selected.sum() if selected.any() else None,
                given_request=tp/yes.sum() if yes.any() else None,
                coverage=tp/present.sum() if present.any() else None,
                coverage_inside_window=(yes&hit).sum()/present.sum() if present.any() else None)


def run(folder):
    source=folder/'detections.jsonl'
    assert checksum(source)==json.loads((ROOT/'field.json').read_bytes())['inputs']['detections.jsonl']
    with source.open() as f:archive=dict(map(json.loads,f))
    win=ROOT/'windows-local.npz'
    assert checksum(win)==json.loads((ROOT/'windows-seal.json').read_bytes())['sha256']
    stored=np.load(win)
    np.testing.assert_array_equal(stored['ticks'],TICKS)
    ix=TICKS//5-1301
    arrays=np.load(ROOT/'local-only.npz')
    curves={}
    for method in ('raw_val','val'):
        active=mass_maps(arrays[method])[0].sum(2)>0
        curves[method]=active[ix]
    results={}
    targets=[[bins(motion(archive,int(t),j)) for t in TICKS] for j in range(3)]
    for i,j in permutations(range(3),2):
        key=CAMERAS[i]+'__'+CAMERAS[j]
        windows=stored[key+'__1'][:,2]
        known=stored[CAMERAS[j]+'__seen_1']
        present=np.array([len(p)>0 for p in targets[j]])
        found=np.array([WINDOWS[idx,p].any() for idx,p in zip(windows,targets[j],strict=True)])
        results[key]={}
        for name,activity in curves.items():
            requested=activity[:,i]
            results[key][name]={label:summarize(requested,present,found,mask) for label,mask in
                    [('all',np.ones_like(known)),('absent',~known),('previous',known)]}
    return results


if __name__=='__main__':
    stats=run(Path(sys.argv[1]))
    dump('trigger.json',stats)
    print(stats['bottom_left__top_left']['raw_val'])
    print(stats['bottom_left__top_left']['val']['all'])

