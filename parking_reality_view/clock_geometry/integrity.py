"""Spot-check temporal integrity with the demuxer's time base and a disjoint sampling grid."""
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np
from base import OUT, dump, pts, read, sha, source, GRID
from clock import features, regions


def verify():
    start=perf_counter()
    stamp=pts()
    manifest=read('source-local.json')
    if sha(source())!=manifest['source_sha'] or sha(GRID)!=manifest['grid_sha']:
        raise ValueError('Local input changed')
    if sha(OUT/'pts-local.npy')!=manifest['pts']:
        raise ValueError('Local times changed')
    patches=np.load(OUT/'clock-patches-local.npy',mmap_mode='r')
    if len(patches)!=len(stamp):
        raise ValueError('Truncated timeline')
    maps=regions()
    indices=sorted(set(range(0,len(stamp),61))|{len(stamp)-1})
    cmd=['ffmpeg','-nostdin','-loglevel','error','-hwaccel','cuda','-hwaccel_output_format','cuda',
         '-i',str(source()),'-map','0:v:0','-an','-sn','-dn','-vf',
         f"select='not(mod(n,61))+eq(n,{indices[-1]})',hwdownload,format=p010le,format=gray",
         '-fps_mode','passthrough','-enc_time_base','demux','-threads','2','-pix_fmt','gray',
         '-f','rawvideo','pipe:1']
    errors=[]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
        for i in indices:
            row=p.stdout.read(1920*1080)
            if len(row)!=1920*1080:
                raise ValueError('Input count mismatch')
            image=np.frombuffer(row,np.uint8).reshape(1080,1920)
            x=features(cv.remap(image,*maps,cv.INTER_LINEAR)).reshape(-1,19,19)[:,4:-4,4:-4]
            errors.append(abs(x-patches[i]))
        if p.stdout.read(1) or p.wait():
            raise ValueError('Invalid number of decoded frames')
    diff=np.asarray(errors)
    r=dict(samples=len(indices),values=diff.size,max_error=diff.max(),nonidentical=int((diff!=0).sum()),
           includes_last=indices[-1]==len(stamp)-1,source_hash_matches=True,elapsed_s=perf_counter()-start)
    print(r)
    dump('integrity.json',r)
    if r['nonidentical']:
        raise ValueError('Reconsider frame alignment')


if __name__=='__main__':
    verify()
