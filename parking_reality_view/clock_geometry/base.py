"""Shared read-only local inputs. No source pixels or precise camera coordinates are published."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import cv2 as cv
import numpy as np

cv.setNumThreads(2)
HOME=Path(os.environ.get('LOCALAPPDATA',Path.home()))
OUT=Path(os.environ.get('CLOCK_GEOMETRY',HOME/'ParkingClockGeometry'))
CACHE=HOME/'ParkingMovingCount'/'aisle'
GRID=HOME/'ParkingRealityView77'/'study77-original'/'metrics.json'
PUBLIC=HOME/'ParkingTemporalOverlap'/'public'
REPORT=Path(__file__).resolve().parents[1]/'reports'/'clock-geometry'
CAMS=('top_left','bottom_left','bottom_right')
KEYS=((0,0),(1,0),(1,1))
PAIRS=((0,1),(0,2),(1,2))
OUT.mkdir(exist_ok=True,parents=True)


def dump(name,data,base=OUT):
    target=base/name
    tmp=target.with_suffix(target.suffix+'.partial')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2,
                              default=lambda v:v.tolist())+'\n',encoding='utf8')
    os.replace(tmp,target)


def read(name):
    return json.loads((OUT/name).read_bytes())


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def source():
    if 'CLOCK_VIDEO' in os.environ:
        path=Path(os.environ['CLOCK_VIDEO'])
    else:
        with (CACHE/'ffmpeg.log').open(encoding='utf8') as f:
            path=Path(re.search(r"from '(.+?)':",f.read(4000)).group(1))
    if not path.exists():raise FileNotFoundError('Set CLOCK_VIDEO to the original recording on the research PC')
    return path


def pts():
    path=OUT/'pts-local.npy'
    src=source()
    stat=(src.stat().st_size,src.stat().st_mtime_ns)
    if path.exists() and tuple(read('source-local.json')['stat'])==stat:
        return np.load(path)
    args=['ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_streams',
          '-show_entries','packet=pts_time:stream=width,height','-of','json',str(src)]
    data=json.loads(subprocess.check_output(args))
    stamps=np.sort([float(p['pts_time']) for p in data['packets']])
    if len(stamps)!=36920 or not np.all(np.diff(stamps)>0):raise ValueError('Source time grid changed')
    if (data['streams'][0]['width'],data['streams'][0]['height'])!=(1920,1080):raise ValueError('Native size')
    np.save(path,stamps)
    dump('source-local.json',dict(stat=stat,source_sha=sha(src),grid_sha=sha(GRID),pts=sha(path)))
    return stamps


def grids(w=432,h=243):
    grid=np.array(json.loads(GRID.read_bytes())['monitor_grid']['grid_xy'])*2
    return [cv.getPerspectiveTransform(np.float32([grid[i,j],grid[i,j+1],grid[i+1,j+1],grid[i+1,j]]),
           np.float32([[0,0],[w,0],[w,h],[0,h]])) for i,j in KEYS]


def frames(stride=1,limit=None):
    ff=['ffmpeg','-nostdin','-loglevel','error','-hwaccel','cuda','-hwaccel_output_format','cuda',
        '-i',str(source()),'-map','0:v:0','-an','-sn','-dn']
    if limit:ff+=['-frames:v',str(limit)]
    select=f"select='not(mod(n,{stride}))'," if stride!=1 else ''
    ff+=['-vf',select+'hwdownload,format=p010le,format=gray','-fps_mode','passthrough','-threads','2',
         '-pix_fmt','gray','-f','rawvideo','pipe:1']
    with subprocess.Popen(ff,stdout=subprocess.PIPE) as p:
        try:
            for tick in range(0,36920,stride):
                raw=p.stdout.read(1920*1080)
                if not raw:break
                if len(raw)!=1920*1080:raise OSError('Partial native frame')
                yield tick,np.frombuffer(raw,dtype=np.uint8).reshape(1080,1920)
            if p.wait():raise ValueError('Video decode failed')
        finally:
            if p.poll() is None:p.kill()


def scan():
    from time import perf_counter
    t=perf_counter()
    stamps=pts()
    stop=int(np.searchsorted(stamps[::3],180))
    assert stop==1800
    path=OUT/'prefix-local.npy'
    samples=np.lib.format.open_memmap(path.with_suffix('.partial'),mode='w+',dtype='uint8',
                                     shape=(3,stop,243,432))
    yy,xx=np.indices((243,432),np.float32)
    maps=[cv.convertMaps(cv.perspectiveTransform(np.dstack([xx,yy]),np.linalg.inv(h)),None,cv.CV_16SC2)
          for h in grids()]
    for idx,frame in frames(3,stop):
        for cam,(p,q) in enumerate(maps):
            cv.remap(frame,p,q,cv.INTER_LINEAR,dst=samples[cam,idx//3])
        if idx%900==0:print('native pre-analysis frame',idx,flush=True)
    assert idx==3*(stop-1)
    samples.flush()
    del samples
    os.replace(path.with_suffix('.partial'),path)
    dump('prefix-local.json',dict(prefix_sha=sha(path),seconds=perf_counter()-t))
    print('prefix ready',stop,round(perf_counter()-t,2),flush=True)


if __name__=='__main__':scan()
