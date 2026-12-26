"""Aggregate-only full-HD-compatible slides rendered from a verified MHP01 evaluation."""
import hashlib
from pathlib import Path
from functools import lru_cache
import json
import math
import os
import subprocess
from PIL import Image,ImageDraw,ImageFont

R=Path(__file__).resolve().parents[1]/'reports/matched-heads'
W,H=1600,900
BG='#f5f7fa'
INK='#122a3a'
SLATE='#42596a'
RULE='#d2dee5'
BLUE='#2d5f9d'
GREEN='#037866'
RED='#b74737'
ARM=['SE','SN','BE','BN']
DATA=['cnr','ndis','pk_camera','epfl']
NAMES=dict(cnr='CNRPark-EXT',ndis='NDISPark',pk_camera='PKLot · UFPR05',epfl='EPFL')
FPS=12
STAY=7


@lru_cache(None)
def font(size,bold):
    name='malgunbd.ttf' if bold else 'malgun.ttf'
    return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts'/name),size)


def put(x,y,s,size=26,c=INK,b=True,align='lm',width=None):
    s=str(s)
    f=font(size,b)
    if width:
        assert draw.textlength(s,font=f)<=width,(s,width)
    draw.text((x,y),s,font=f,fill=c,anchor=align)


def rule(y,start=74,end=1526):
    draw.line((start,y,end,y),fill=RULE,width=2)


def canvas(p,title,subtitle,foot):
    global draw
    im=Image.new('RGB',(W,H),BG)
    draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,20,H),fill=GREEN)
    put(74,61,'PARKING    /    MHP01          •          검출 출력 방식 비교',23,GREEN)
    put(1526,61,f'{p:02}   /   05',24,SLATE,True,'rm')
    put(73,139,title,48,width=1425)
    put(76,210,subtitle,26,SLATE,False,width=1444)
    rule(253)
    rule(797)
    put(74,842,foot,23,SLATE,False,width=1440)
    return im


def bar(x,y,width,value,top,color,progress=1,height=26):
    draw.rectangle((x,y-height//2,x+width,y+height//2),fill='#e3ebef')
    w=round(width*value/top*progress)
    if w>0:
        draw.rectangle((x,y-height//2,x+w,y+height//2),fill=color)


def page1(r,t):
    d=r['site']
    im=canvas(1,'입력 영상을 고정하면 어떤 출력이 더 정확할까?',
              '세 카메라 × 124시점   /   화면당 평균 절대 오차(MAE)   /   단위는 대, 작을수록 좋음',
              'SE와 SN은 같은 분할 모델, BE와 BN은 같은 검출 전용 모델입니다. 화면별 대수는 주차장 고유 차량 수와 다릅니다.')
    put(75,305,'가중치와 출력',25,SLATE)
    for j,s in enumerate(['P   기존 패널 영상','R   원본에서 추출']):
        put(515+j*528,305,s,26)
    top=max(math.ceil(d[k+a]['all']['mae']*5)/5 for k in 'PR' for a in ARM)
    for i,(a,desc) in enumerate(zip(ARM,['분할  ·  일대일','분할  ·  일대다 + NMS','검출  ·  일대일','검출  ·  일대다 + NMS'])):
        y=389+107*i
        c=(BLUE,GREEN)[i%2]
        put(75,y,a,31,c)
        put(162,y,desc,25,INK,False)
        for j,k in enumerate('PR'):
            x=515+j*528
            v=d[k+a]['all']['mae']
            bar(x,y,348,v,top,c,t)
            put(x+461,y,f'{v:.3f}',32,INK,True,'rm')
    put(76,756,'가로축    0  –  '+f'{top:.1f}대',21,SLATE,False)
    return im


def page2(r,t):
    d=r['site']
    im=canvas(2,'평균 오차가 줄어도 수량이 안정적으로 유지될까?',
           '분할 모델의 두 출력을 같은 시각에서 비교   /   세 화면에서 각각 맞힌 시점과 합계만 맞힌 시점을 구분',
           '증감은 화면별 10초 간격의 순변화입니다. 3개 화면에서 합계 오차가 상쇄된 경우는 동시 정답에서 제외했습니다.')
    cols=['화면별 정답 ↑','세 화면 동시 ↑','합계만 일치','증감량 정답 ↑','무변화 오판 ↓']
    coords=[404,665,911,1164,1425]
    for x,desc in zip(coords,cols):
        put(x,310,desc,24,SLATE,True,'mm')
    for i,key in enumerate(('PSE','PSN','RSE','RSN')):
        v=d[key]['all']
        c=GREEN if key[2]=='N' else BLUE
        y=395+98*i
        put(75,y,key[0]+'   /   '+key[1:],30,c)
        for x,k,n in zip(coords,['exact','joint','sum_only','change_hit','stable_wrong'],
                         ['n','times','times','changes','stable']):
            put(x,y,f"{v[k]} / {v[n]}",29,INK,True,'mm')
            bar(x-95,y+34,190,v[k],v[n],RED if k=='stable_wrong' else c,t,8)
    return im


def page3(r,t):
    im=canvas(3,'차량의 위치와 윤곽도 함께 맞는지 확인했습니다',
              '공개 자료별 F1   /   분할 SE → SN   /   마스크 IoU 0.75, EPFL은 가시 상자 IoU 0.50',
              '오른쪽은 수량과 모든 상자가 일대일로 일치한 이미지 수입니다. 주석 파일이 없는 이미지는 채점에서 제외했습니다.')
    for x,desc in [(75,'평가 집합'),(505,'F1  (%)'),(959,'변화 (%p)'),(1218,'수량·위치 동시 ↑')]:
        put(x,310,desc,25,SLATE)
    for i,k in enumerate(DATA):
        d=r['public'][k]
        field='box50_f1' if k=='epfl' else 'mask75_f1'
        a,b=[d[m][field]*100 for m in ARM[:2]]
        y=398+102*i
        diff=b-a
        put(75,y-9,NAMES[k],27)
        put(75,y+23,f"{d['SE']['images']:,}장",20,SLATE,False)
        put(485,y-10,f'{a:.2f}   →   {b:.2f}',28)
        bar(484,y+19,325,a,100,BLUE,t,7)
        bar(484,y+31,325,b,100,GREEN,t,7)
        put(1028,y,f'{diff:+.2f}',30,GREEN if diff>=0 else RED,True,'mm')
        put(1316,y,f"{d['SE']['box50_joint']}   →   {d['SN']['box50_joint']}",30,INK,True,'mm')
    return im


def overlap(r,t):
    im=canvas(4,'합계만 보면 놓치는 좌하 화면의 과다 검출',
           '원본 패널 R   /   일대일 → 일대다 + NMS   /   카메라별 평균 절대 오차와 세 화면 합계의 오차',
           '같은 차종에서 상자 IoU ≤ 0.60, 차체 마스크 IoU > 0.60인 경우입니다. 차량별 독립 정답이 없어 중복 확정은 보류합니다.')
    colors=(BLUE,GREEN)
    put(75,304,'화면당 오차 (대)',24,SLATE)
    vals=[(k,[r['site']['R'+a]['camera'][k]['mae'] for a in ARM[:2]]) for k in
          ('top_left','bottom_left','bottom_right')]
    vals.append(('sum',[r['site']['R'+a]['all']['sum_mae'] for a in ARM[:2]]))
    for i,((k,v),label) in enumerate(zip(vals,['좌상','좌하','우하','합계 오차'])):
        y=381+i*107
        put(75,y,label,27)
        for j,n in enumerate(v):
            yy=y-18+36*j
            put(245,yy,ARM[j],22,colors[j])
            bar(296,yy,410,n,2.2,colors[j],t,18)
            put(820,yy,f'{n:.3f}',24,INK,True,'rm')
        if i==2:
            rule(y+53,75,845)
    draw.rectangle((911,291,1526,752),fill='#e6eef4')
    put(952,350,'좌하에서 두 검출의 차체가 겹친 시점',26,SLATE)
    x=r['diagnosis']['pair_overlap']['RS']['bottom_left']
    put(949,449,f"{x['exception_over']} / {x['exception_frames']}시점 과다 집계",43,RED)
    put(952,528,'이 구간에 같은 차종의 추가 검출이',27,INK,False)
    put(952,579,f"총 {x['exception_boxes']}회 있었습니다.",27,INK,False)
    put(952,686,'집계 횟수에는 같은 차량의 반복 관측이 포함됩니다.',20,SLATE,False)
    return im


def page5(r,t):
    im=canvas(5,'세 화면을 처리하는 비용과 적용 판단',
              'RTX 5060 Ti   /   FP16, 한 장씩 순차 처리   /   세 화면 한 묶음의 지연 p95   단위 ms',
              'R은 메모리에서 읽는 단계부터 측정했습니다. 원본 해독·보정은 별도 준비 비용이며 실시간 카메라 지연은 미측정입니다.')
    speed=r['speed']
    top=math.ceil(max(speed[s][a]['bundle_ms']['p95'] for a in ARM for s in 'PR')/50)*50
    for ix,(a,s) in enumerate(zip(ARM,['분할 · 일대일','분할 · 일대다','검출 · 일대일','검출 · 일대다'])):
        y=336+114*ix
        put(75,y,a,31)
        put(154,y,s,24,SLATE,False)
        for j,k in enumerate('PR'):
            c=(BLUE,GREEN)[j]
            v=speed[k][a]['bundle_ms']['p95']
            yy=y-18+j*36
            put(390,yy,k,22,c)
            bar(438,yy,365,v,top,c,t,17)
            put(920,yy,f'{v:.1f}',24,INK,True,'rm')
    draw.rectangle((994,290,1526,753),fill=INK)
    gate=r['gates']['primary']
    put(1038,352,'사전 비교 조건',26,'#b5ddd9')
    put(1038,429,f'{sum(gate.values())} / {len(gate)} 통과',45,'white')
    for j,v in enumerate(['고유 차량 수 미검증','현장 차량 ID 미검증','Jetson 실기 미측정']):
        put(1038,529+j*51,v,26,'white',False)
    return im


def main():
    data=(R/'metrics.json').read_bytes()
    assert hashlib.sha256(data).hexdigest()==json.loads((R/'checks.json').read_bytes())['metrics_sha256']
    r=json.loads(data)
    r['diagnosis']=json.loads((R/'diagnostic.json').read_bytes())
    assert r['diagnosis']['metrics_sha256']==hashlib.sha256(data).hexdigest()
    seq=[page1,page2,page3,overlap,page5]
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24',
         '-r',str(FPS),'-i','pipe:0','-an','-vcodec','libx264','-threads','4','-crf','18',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(R/'MHP01.mp4')]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for j,fn in enumerate(seq):
            still=fn(r,1)
            still.save(R/(('field','changes','transfer','overlap','processing')[j]+'.png'))
            raw=still.tobytes()
            for frame in range(STAY*FPS):
                ratio=min((frame+1)/12,1)
                proc.stdin.write(raw if ratio==1 else fn(r,1-(1-ratio)**3).tobytes())
    finally:
        proc.stdin.close()
        code=proc.wait()
    if code:
        raise RuntimeError(code)


if __name__=='__main__':
    main()
