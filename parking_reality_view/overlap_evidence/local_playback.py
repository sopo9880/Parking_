"""Local-only synchronized three-camera diagnostic. Never export these frames to a report."""
from time import perf_counter
from pathlib import Path
import subprocess
import json
import os

import cv2 as cv
import numpy as np

from anchors import sealed, inputs, base
from frozen import LOCAL, OLD, OUT, HERE, NAMES, sha, save, read
from local_demo import word, INK, LIGHT, WHITE, TEAL, MUTED

W,H=1920,1040
SW,SH=608,342
ON=(77,226,153)
NEW=(36,184,254)
GREY=(158,143,132)
DIM=(81,63,49)
NATIVE=LOCAL/'ParkingHumanValidation'/'media'


def point(box):
    x,y,r,b=box
    return (max(7,min(SW-8,int((x+r)*SW/2))),max(7,min(SH-8,int(b*SH))))


def show_points(panel,diagram,boxes,model,hits,is_online):
    by={j:i for i,j in hits}
    if is_online:
        for i,box in enumerate(model):
            p=point(box)
            cv.circle(diagram,p,6,GREY,1,cv.LINE_AA)
    for j,box in enumerate(boxes):
        a,b,c,d=np.rint(np.asarray(box)*[SW,SH,SW,SH]).astype(int)
        p=point(box)
        col=(201,176,122) if not is_online else (ON if j in by else NEW)
        cv.rectangle(panel,(a,b),(c,d),col,2,cv.LINE_AA)
        cv.circle(panel,p,3,(12,18,22),-1,cv.LINE_AA)
        cv.circle(panel,p,2,col,-1,cv.LINE_AA)
        if is_online and j in by:
            q=point(model[by[j]])
            cv.line(diagram,p,q,ON,2,cv.LINE_AA)
            cv.circle(diagram,q,9,ON,1,cv.LINE_AA)
        cv.circle(diagram,p,5,col,-1,cv.LINE_AA)


def frames(info):
    items=inputs()
    model=sealed()
    nodes=model['anchors']
    caps=[cv.VideoCapture(str(NATIVE/(n+'.mp4'))) for n in NAMES]
    gray=np.load(base.CACHE/'gray.npy',mmap_mode='r')
    checks=[]
    background=np.full((H,W,3),INK,np.uint8)
    word(background,32,25,'세 화면에서 확인한 차량 위치',36,WHITE,True)
    word(background,32,84,'현장 보관 전용     /     현재 화면의 검출 상자와 화면별 반복 위치     /     2 FPS',21,(209,217,207))
    word(background,32,931,'●  반복 위치에 배정',22,ON,True)
    word(background,326,931,'●  미배정 검출',22,NEW,True)
    word(background,577,931,'○  반복 위치 후보',22,(205,200,188),True)
    word(background,902,931,'아래 도식은 각 화면의 영상 좌표입니다. 빈 원은 빈자리를 뜻하지 않습니다.',22,LIGHT)
    word(background,32,984,'카메라 간 위치와 중복 관계가 검증되지 않아 전체 고유 차량 수와 시설 입출차는 표시하지 않습니다.',21,(211,216,208))
    for j,label in enumerate(('좌상','좌하','우하')):
        x=32+624*j
        word(background,x,144,label+' CCTV',26,LIGHT,True)
        background[562:904,x:x+SW]=DIM
        for m in range(1,6):
            cv.line(background,(x+int(SW*m/6),562),(x+int(SW*m/6),903),(101,81,64))
        for m in range(1,4):
            cv.line(background,(x,562+int(SH*m/4)),(x+SW-1,562+int(SH*m/4)),(101,81,64))
    n=0
    records=[]
    try:
        if not all(c.isOpened() and c.get(cv.CAP_PROP_FPS)==2 and c.get(cv.CAP_PROP_FRAME_COUNT)==2461
                   for c in caps):raise ValueError('Need local aligned media')
        for idx,step in enumerate(items):
            if step['t']%5:continue
            r=model['records'][n]
            assert r['t']==step['t']==n*5
            screen=background.copy()
            is_online=r['held']
            clock=f'{n//120:02}:{(n//2)%60:02}.{n%2*5}'
            word(screen,1640,29,clock,36,LIGHT,True)
            word(screen,1235,82,'위치 지도 적용 중' if is_online else '처음 5분 수집 중  ·  현재 검출만 표시',23,ON,True)
            brief=[]
            for j,cap in enumerate(caps):
                ok,im=cap.read()
                if not ok or im.shape[:2]!=(486,864):raise ValueError('Panel shape')
                small=cv.cvtColor(cv.resize(im,(216,122),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                checks.append(float(cv.absdiff(gray[idx,j],small).mean()))
                k=str(j+1)
                boxes=step['by_camera_xyxy'][k]
                hits=r['hits'][k] if is_online else []
                assert r['raw'][k]==len(boxes)
                x=32+624*j
                panel=cv.resize(im,(SW,SH),interpolation=cv.INTER_AREA)
                diagram=screen[562:904,x:x+SW]
                show_points(panel,diagram,boxes,nodes[k] if is_online else [],hits,is_online)
                screen[198:540,x:x+SW]=panel
                msg=f'관측 {len(boxes):2}'
                if is_online:msg+=f'   /   반복 {len(hits):2}   /   미배정 {len(boxes)-len(hits):2}'
                word(screen,x+200,148,msg,21,WHITE,True)
                brief.append([len(boxes),len(hits) if is_online else None])
            records.append(brief)
            n+=1
            yield screen
        assert n==2461
        info.update(n=n,checks=len(checks),mean_abs_gray=float(np.mean(checks)),
                    max_mean_abs_gray=float(max(checks)))
        save(OUT/'timeline-private.json',records)
    finally:
        for cap in caps:cap.release()


def run():
    if OUT.resolve().is_relative_to(HERE.parents[1].resolve()):raise ValueError('Use a local non-repository folder')
    t=perf_counter()
    cv.setNumThreads(2)
    dest=OUT/'positions-private.mp4'
    tmp=dest.with_name('partial-'+dest.name)
    ff=['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-y','-f','rawvideo',
        '-pix_fmt','bgr24','-s',f'{W}x{H}','-framerate','2','-i','pipe:0','-an','-c:v',
        'h264_nvenc','-preset','p4','-rc','vbr','-cq','20','-b:v','0','-pix_fmt','yuv420p',
        '-g','10','-movflags','+faststart',str(tmp)]
    info=dict(inputs=read(OUT/'anchors-seal.json')['sealed'])
    with subprocess.Popen(ff,stdin=subprocess.PIPE) as pipe:
        try:
            for im in frames(info):pipe.stdin.write(memoryview(im))
        finally:pipe.stdin.close()
        if pipe.wait():raise ValueError('Encoder failed')
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
          'stream=codec_name,duration,width,height,nb_frames','-of','json',str(tmp)]))['streams']
    assert len(probe)==1 and int(probe[0]['nb_frames'])==2461
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(tmp),'-f','null','-'],check=True)
    assert info['checks']==7383
    os.replace(tmp,dest)
    info.update(video=probe[0],runtime_s=perf_counter()-t)
    save(OUT/'playback.json',info)
    print(info)


if __name__=='__main__':run()
