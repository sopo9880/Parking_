"""Render private result streams locally, without an LLM or a human viewing the frames."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import os
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from base import CAMS, CACHE, OUT, HOME, read, dump, sha
from parking_detect import DEFAULT
from three_trial import PREDICTED

W,H=1920,850
SW,SH=608,456
INK=(44,34,17)
LIGHT=(249,246,241)
WHITE=(255,255,255)
MUTED=(124,105,83)
TEAL=(116,114,0)
ORANGE=(11,92,205)
PENS=[(101,248,250),(99,247,145),(255,183,135),(190,145,255)]


@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts'/('malgunbd.ttf' if bold else 'malgun.ttf')),size)


@lru_cache(450)
def typeface(text,size,color,bold):
    style=font(size,bold)
    a,b,c,d=style.getbbox(text)
    img=Image.new('RGBA',(c-a+3,d-b+3),(0,0,0,0))
    ImageDraw.Draw(img).text((1-a,1-b),text,font=style,fill=tuple(color[::-1])+(255,))
    return np.array(img)


def word(frame,x,y,text,size=25,color=INK,bold=False):
    p=typeface(str(text),size,color,bold)
    h,w=p.shape[:2]
    dst=frame[y:y+h,x:x+w]
    if dst.shape[:2]!=(h,w):raise ValueError('Frame label overflow')
    t=p[:,:,3:4]/255.
    dst[:]=dst*(1-t)+p[:,:,:3][:,:,::-1]*t


def backdrop(park):
    f=np.full((H,W,3),LIGHT,np.uint8)
    title='반복 관측한 주차 위치의 연결' if park else '현대 주차장  ·  세 화면의 차량 관측'
    subtitle=('CNR-EXT     /     세 카메라     /     날짜별 관측 묶음' if park else
              '로컬 원본에서 추출한 패널     /     관측 2 FPS     /     YOLOv8m 960')
    word(f,36,23,subtitle,21,TEAL,True)
    word(f,34,66,title,40,INK,True)
    for j,tag in enumerate(('카메라 1','카메라 2','카메라 3') if park else ('좌상','좌하','우하')):
        x=32+j*(SW+16)
        cv.rectangle(f,(x,142),(x+SW-1,673),WHITE,-1)
        word(f,x+16,160,tag,26,INK,True)
    cv.rectangle(f,(0,700),(W,H),INK,-1)
    if park:
        word(f,36,728,'P 번호는 같은 주차 위치라는 가설입니다. 차량 ID가 아닙니다.',26,WHITE,True)
        word(f,36,788,'흰 점은 위치 후보가 하나인 관측입니다. 사진 간격이 일정하지 않으며 최대 5분 차이가 있습니다.',20,LIGHT)
    else:
        word(f,36,728,'상자는 각 카메라가 관측한 위치입니다. 화면 사이의 중복은 확인되지 않았습니다.',25,WHITE,True)
        word(f,36,787,'같은 녹화 프레임  ·  개별 채널의 시차는 미확인  ·  실제 시설 전체 차량 수와 공통 물리 좌표는 보류',21,LIGHT)
        for j in range(3):
            word(f,48+j*(SW+16),606,'검출 상자',23,MUTED)
    return f


def mark(panel,boxes,hits=None):
    h,w=panel.shape[:2]
    for j,box in enumerate(boxes):
        a,b,c,d=np.rint(np.array(box[:4])*[w,h,w,h]).astype(int)
        centered=((a+c)//2,(b+d)//2)
        if hits is None:
            cv.rectangle(panel,(a,b),(c,d),(65,245,192),1,cv.LINE_AA)
            cv.circle(panel,centered,2,(255,240,48),-1,cv.LINE_AA)
        elif j in hits:
            k=hits[j]
            if k==0:
                cv.circle(panel,centered,4,(0,0,0),-1,cv.LINE_AA)
                cv.circle(panel,centered,3,WHITE,-1,cv.LINE_AA)
            else:
                pen=PENS[k%len(PENS)]
                cv.rectangle(panel,(a,b),(c,d),pen,2)
                x=min(w-40,max(2,centered[0]-17));y=min(h-5,max(18,centered[1]+5))
                cv.rectangle(panel,(x-1,y-14),(x+34,y+4),INK,-1)
                cv.putText(panel,f'P{k:02}',(x,y),cv.FONT_HERSHEY_SIMPLEX,.48,pen,1,cv.LINE_AA)


def parking(frames,props):
    output=OUT/'cli-private'
    model=read('cli-private/locations.json')
    groups=[json.loads(s) for s in (output/'bundles.jsonl').read_bytes().splitlines()]
    if sha(OUT/PREDICTED)!=read('three-seal.json')['sealed']:raise ValueError('Mismatched trial')
    truth=read(PREDICTED)
    assert model==truth['models']['1-2-3']
    audit=[r for r in truth['table'] if r['cameras']==[1,2,3]]
    files={}
    for c in [1,2,3]:
        for path in (frames/f'camera{c}').rglob('*.jpg'):
            d,h,m,_=path.stem.split('_')
            files[c,d,60*int(h)+int(m)]=path
    edges=[(tuple(a),tuple(b)) for a,b in model['retained']]
    neighbors={}
    for a,b in edges:
        neighbors.setdefault(a,{a}).add(b)
        neighbors.setdefault(b,{b}).add(a)
    roots=sorted(set(min(u) for u in neighbors.values()))
    bg=backdrop(True)
    props.update(checked_cli_sets=0,same_slot_candidates=len(edges))
    for idx,(r,check) in enumerate(zip(groups,audit,strict=True)):
        f=bg.copy()
        assert r['day']==check['day'] and r['minutes']==check['minutes']
        assert r['candidate_location_count']==check['guarded']['count']
        assert set(map(tuple,check['active']))=={(s['camera'],s['anchor']) for s in r['active_locations']}
        props['checked_cli_sets']+=1
        word(f,1345,39,'관측 묶음  %03d / %03d'%(idx+1,len(groups)),27,INK,True)
        word(f,1345,85,'촬영 시각 차이  %d분'%r['span_minutes'],21,MUTED)
        for k,t in enumerate(r['minutes']):
            x=32+k*(SW+16); c=k+1
            im=cv.imdecode(np.frombuffer(files[c,r['day'],t].read_bytes(),np.uint8),cv.IMREAD_COLOR)
            panel=cv.resize(im,(SW,SH),interpolation=cv.INTER_AREA)
            slots={}
            for ev in r['active_locations']:
                if ev['camera']!=c:continue
                key=(c,ev['anchor'])
                slots[ev['box']]=(roots.index(min(neighbors[key]))+1) if key in neighbors else 0
            mark(panel,r['by_camera_xyxy'][str(c)],slots)
            f[217:217+SH,x:x+SW]=panel
            word(f,x+300,161,'%02d:%02d   ·   위치 후보 %d곳'%(t//60,t%60,len(slots)),23,TEAL,True)
        word(f,1410,724,'중복 가설 반영 전 → 후',22,LIGHT,True)
        word(f,1410,767,'%d  →  %d곳'%(len(r['active_locations']),r['candidate_location_count']),41,(165,238,129),True)
        yield f


def field(props):
    path=OUT/'field-observations-local.json'
    if sha(path)!=read('field-coverage.json')['record_hash']:raise ValueError('Mismatched timeline')
    items=read('field-observations-local.json')['samples']
    gray=np.load(CACHE/'gray.npy',mmap_mode='r')
    assert len(items)==len(gray)
    clips=[cv.VideoCapture(str(HOME/'ParkingHumanValidation'/'media'/(c+'.mp4'))) for c in CAMS]
    checks=[]
    bg=backdrop(False)
    try:
        assert all(v.isOpened() and v.get(cv.CAP_PROP_FPS)==2 and v.get(cv.CAP_PROP_FRAME_COUNT)==2461 for v in clips)
        k=0
        for it,row in enumerate(items):
            if row['t']%5:continue
            assert k*5==row['t']
            f=bg.copy()
            word(f,1420,45,'로컬 재생  %02d:%02d.%d'%(k//120,k//2%60,5*(k%2)),29,INK,True)
            word(f,1420,87,'각 화면의 영상 좌표',22,TEAL)
            n=0
            for j,clip in enumerate(clips):
                ok,im=clip.read()
                assert ok and im.shape[:2]==(486,864)
                if k%20==0:
                    small=cv.cvtColor(cv.resize(im,(216,122),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
                    checks.append(cv.absdiff(gray[it,j],small).mean())
                panel=cv.resize(im,(SW,342),interpolation=cv.INTER_AREA)
                observed=row['by_camera_xyxy'][str(j+1)]
                mark(panel,observed)
                x=32+j*(SW+16)
                f[218:560,x:x+SW]=panel
                word(f,x+483,598,'%2d개'%len(observed),31,TEAL,True)
                n+=len(observed)
            word(f,1480,724,'상자 합계  %d개'%n,28,(165,238,129),True)
            word(f,1480,783,'중복 미제거',22,LIGHT)
            k+=1
            yield f
        assert k==2461
        props.update(alignment_samples=len(checks),mean_luma_absdiff=np.mean(checks),
                     max_panel_mean_absdiff=max(checks))
    finally:
        for cap in clips:cap.release()


def encode(path,images,fps):
    ff=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24',
        '-s',f'{W}x{H}','-framerate',str(fps),'-i','pipe:0','-an','-c:v','h264_nvenc','-preset','p4',
        '-rc','vbr','-cq','20','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(ff,stdin=subprocess.PIPE) as proc:
        try:
            for count,im in enumerate(images,1):
                proc.stdin.write(memoryview(im))
                if count%600==0:print(count,flush=True)
        finally:
            proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError('Video encoding failed')
    video=json.loads(subprocess.check_output(['ffprobe','-loglevel','error','-show_entries',
        'stream=codec_name,duration,width,height,nb_frames','-of','json',str(path)]))['streams']
    assert len(video)==1 and int(video[0]['nb_frames'])==count
    return video[0]


def main():
    args=argparse.ArgumentParser()
    args.add_argument('which',choices=['parking','field'],nargs='+')
    args.add_argument('--frames',type=Path,default=DEFAULT)
    options=args.parse_args()
    if OUT.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError('Keep private data outside the project')
    for key in options.which:
        t=perf_counter()
        props={}
        frames=parking(options.frames,props) if key=='parking' else field(props)
        info=encode(OUT/(key+'-private.mp4'),frames,2)
        props.update(video=info,runtime_s=perf_counter()-t)
        print(key,props,flush=True)
        dump(key+'-video.json',props)


if __name__=='__main__':
    main()
