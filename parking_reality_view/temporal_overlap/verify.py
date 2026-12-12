"""Verify sealed inputs, reductions, playback isolation and browser outputs. Never display site images."""
import argparse
import csv
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request,urlopen
import zipfile

import numpy as np

from blind import evaluate as blind_evaluate
from crop import TICKS, METHODS, compare, proposals
from crop_audit import inspect
from datasets import ASSETS, asset
from epfl_crop import evaluate as public_score
from publish import ALLOWED, REPORT, check
from transfer import ROOT, checksum


def get(stem):
    return json.loads((ROOT/(stem+'.json')).read_bytes())


def serialized(o):
    return json.loads(json.dumps(o,allow_nan=False,default=lambda v:v.tolist()))


def compare_publication():
    expected={k+'.json' for k in ALLOWED}
    assert {f.name for f in REPORT.glob('*.json')}==expected
    for stem in ALLOWED:
        record=json.loads((REPORT/(stem+'.json')).read_bytes())
        check(record)
        local=get(stem)
        if stem=='crop':local['resources'].pop('media_sha256')
        assert record==local,stem
    for name,n in [('windows',240),('directions',12),('detection',8),('public-vehicles',4)]:
        with (REPORT/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            assert len(list(csv.DictReader(f)))==n
    html=(REPORT/'index.html').read_text('utf8')
    assert '__AGGREGATE__' not in html
    assert all(bad not in html.lower() for bad in [
        'localhost','127.0.0.1','<img','<video','<iframe','replay-private','/local','data:image','fetch('])
    print('Verified aggregate exports and public-page isolation')


def verify_logs(folder):
    for filename,h in get('field')['inputs'].items():assert checksum(folder/filename)==h
    with (folder/'detections.jsonl').open(encoding='utf8') as f:archive=dict(map(json.loads,f))
    assert serialized(blind_evaluate(ROOT/'windows-local.npz',archive))==get('windows')['directions']
    roi=ROOT/'roi-local.npy'
    assert checksum(roi)==get('crop')['decision_hash']
    matrix=np.load(roi)
    np.testing.assert_array_equal(proposals(archive),matrix)
    raw=get('crop-local')
    pred={k:{int(t):np.asarray(x).reshape(-1,6) for t,x in rows.items()} for k,rows in raw.items()}
    assert compare(pred['full'],pred,matrix)==get('crop')['same_frame']
    assert serialized(inspect(raw,matrix))==get('crop_audit')
    replay=get('replay-private')
    assert all(r['t']==t/10 for r,t in zip(replay['records'],TICKS,strict=True))
    for i,method in enumerate(METHODS):
        a=get('crop')['same_frame'][method]
        assert a['active_frames']==len(replay['active'])
        assert a['matched']==sum(sum(r['choices'][i]['matches']) for r in replay['records'])
    print('Verified 2/5 Hz cache, all windows, ROI timing, matching and replay')
    for k in ASSETS:asset(k)
    p=public_score()
    old=get('epfl_crop')
    assert all(serialized(v)==old[k] for k,v in p.items())
    for k,rec in get('complement')['epfl'].items():
        total=rec['all']
        assert total['base']==old['totals']['full']['hit']
        assert total['added_boxes']==old['totals'][k]['proposals']
        assert total['residual_hit']<=total['extra']
        assert total['distinct_recovered_annotations']<=total['residual_hit']
        assert total['unmatched_increment']+total['extra']==total['added_boxes']
    for key,rows in get('trigger').items():
        for channel,r in rows.items():
            assert r['all']['times']==get('windows')['n_queries']
            assert r['all']['movement']==get('windows')['directions'][key]['1']['all']['frames']
            for data in r.values():
                assert data['requests_with_motion']+data['requests_without_motion']==data['requests']
                assert data['movement']==data['requests_with_motion']+data['missed_movement']
                assert data['hits_in_window']<=data['requests_with_motion']
    print('Verified public checksums and independently rescored stored EPFL detections')


def check_browser():
    for s in ['local','public']:
        item=get(s+'-browser')['recorded']
        assert item['codec_name']=='h264' and item['nb_frames']=='216'
    for path,status,headers in [('/',200,{}),('/summary',200,{}),('/local',200,{}),
            ('/README.md',404,{}),('/../capture.json',404,{}),('/local',403,{'Host':'example.org'}),
            ('/top_left.mp4',206,{'Range':'bytes=0-127'}),('/local',416,{'Range':'bytes=9000000000-'})]:
        try:
            with urlopen(Request('http://127.0.0.1:8791'+path,headers=headers),timeout=4) as res:
                assert res.status==status
                assert res.getheader('Cross-Origin-Resource-Policy')=='same-origin'
                if status==206:assert len(res.read())==128
        except HTTPError as exc:
            assert exc.code==status
    print('Verified loopback, route restrictions, partial requests and both playback records')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--browser',action='store_true')
    args=parser.parse_args()
    if not __debug__:raise SystemExit('Use Python without -O')
    verify_logs(args.archive)
    compare_publication()
    if args.browser:check_browser()

