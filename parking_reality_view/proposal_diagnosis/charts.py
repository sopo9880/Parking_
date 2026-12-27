"""Scientific charts and silent aggregate video. No media loader or detector dependency."""
from functools import lru_cache
from pathlib import Path
import os
import hashlib
import json
import subprocess
import math
from PIL import Image,ImageDraw,ImageFont

D=Path(__file__).resolve().parents[1]/'reports/proposal-diagnosis'
BLUE='#295489'
TEAL='#00685d'
INK='#172f43'
GRAY='#4d657a'
LIGHT='#e1e9ef'
RUST='#9a441f'
REF='#e0f1ef'
WHITE='#ffffff'
BG='#f6f9fa'
NAMES={'A':'이전 분할','M':'일괄 억제','V':'이전 대조','S':'이전 보완','N':'독립 960','T':'독립 1536',
       'H':'기존 1536','R':'재확인','J':'R + 보완','K':'S + 보완','D':'이력 사용'}
FPS=12
LEN=8


@lru_cache(None)
def font(sz,bold):
    return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts'/('malgunbd.ttf' if bold else 'malgun.ttf')),sz)


def text(x,y,value,sz=23,color=INK,bold=True,anchor='lm',w=1460):
    v=str(value)
    while sz>16 and pen.textlength(v,font=font(sz,bold))>w:
        sz-=1
    assert pen.textlength(v,font=font(sz,bold))<=w,(v,w)
    pen.text((x,y),v,fill=color,font=font(sz,bold),anchor=anchor)


def line(y):
    pen.line((64,y,1536,y),fill='#c5d3dc',width=2)


def frame(n,title,subtitle,foot):
    global pen
    im=Image.new('RGB',(1600,900),color=BG)
    pen=ImageDraw.Draw(im)
    pen.rectangle((0,0,1600,9),fill=TEAL)
    text(65,63,'주차장 차량 검출 연구    /    PDG01',23,TEAL)
    text(1532,63,f'{n:02d}     /     06',24,GRAY,True,'rm')
    text(62,133,title,48)
    text(65,204,subtitle,25,GRAY,False)
    line(248)
    line(794)
    text(66,841,foot,23,GRAY,False)
    return im


def bar(x,y,w,v,limit,t,color=TEAL,h=13):
    pen.rectangle((x,y-h//2,x+w,y+h//2),fill=LIGHT)
    length=round(w*t*v/limit)
    if length>0:
        pen.rectangle((x,y-h//2,x+length,y+h//2),fill=color)


def label(y,k):
    color=TEAL if k in 'RJK' else BLUE if k in 'NT' else INK
    if k in 'RJK':
        pen.rounded_rectangle((57,y-23,1543,y+23),10,fill=REF)
    text(74,y,k,27,color)
    text(133,y,NAMES[k],23,INK,False)
    return color


def panels(m,t):
    im=frame(1,'차량 수 오차는 어느 화면에서 달라졌나?',
        '20분 30초 녹화에서 10초 간격 124시점 측정    /    차량 수 평균 절대 오차가 작을수록 좋음',
        '각 화면을 별도로 셉니다. 동일 차량이 여러 화면에 보일 수 있어 화면 수량의 합으로 시설 전체 대수를 판단하지 않습니다.')
    models='AMVSNTRJKD'
    rows=m['field']['site']
    cols=['top_left','bottom_left','bottom_right']
    high=max(rows[k]['camera'][c]['mae']for k in models for c in cols)
    for j,s in enumerate(('좌상','좌하','우하','평균')):
        text(352+j*310,287,s+'  ·  대',23,GRAY)
    for i,k in enumerate(models):
        y=341+46*i
        col=label(y,k)
        for j,c in enumerate(cols+['all']):
            v=(rows[k]['all'] if c=='all' else rows[k]['camera'][c])['mae']
            x=349+j*310
            bar(x,y,158,v,high,t,col)
            text(x+260,y,f'{v:.3f}',24,col,True,'rm')
    return im


def conflicts(m,t):
    im=frame(2,'한 차체를 두 번 보거나, 다른 차체를 놓쳤을까?',
        '독립 검출기가 원래 마스크 두 개를 어떻게 지지하는지 비교    /    같은 차량의 반복 관측 포함',
        '독립 검출은 자체 상자를 사용합니다. 조건부 분할은 원래 상자를 받으므로 스스로 차량을 발견했다는 근거로 쓰지 않습니다.')
    c=m['field']['disagreements']
    for i,(name,q) in enumerate([('좌하    기존 겹침 의심',c['bottom_left']['old_overlaps']),
                                ('좌상    크게 겹친 추가 검출',c['top_left']['B_high'])]):
        x=64+i*745
        pen.rounded_rectangle((x,288,x+720,744),16,fill=WHITE,outline=LIGHT,width=2)
        text(x+34,349,name,27)
        text(x+674,349,str(q['n'])+'건',33,TEAL,True,'rm')
        for j,(tag,cap) in enumerate([('one','한 차체 지지'),('two','두 차체 지지'),('unclear','근거 부족')]):
            y=437+j*73
            text(x+36,y,cap,24)
            bar(x+245,y,307,q[tag],q['n'],t,[TEAL,BLUE,GRAY][j],19)
            text(x+671,y,q[tag],26,INK,True,'rm')
        text(x+36,683,'조건부 마스크끼리도 IoU 0.60 초과',23,GRAY,False)
        text(x+670,683,q['second_overlap'],29,BLUE,True,'rm')
    return im


def funnel(m,t):
    s=m['public']['public']['stages']['small']
    n=s['N']['n']
    im=frame(3,'작은 차량은 어느 단계에서 놓쳤나?',
        f'공개 주차장 사진의 소형 주석 {n:,}건   /   정답과 대응한 마지막 단계별로 한 번씩 집계',
        '단계마다 가장 잘 맞는 후보는 다를 수 있습니다. 원인별 확정 진단은 아니며 제안은 RPN 자체 필터를 지난 후의 결과입니다.')
    rows=[('matched','최종 마스크 적중'),('assignment','다른 차량에 배정'),('mask_shape','상자만 적중'),
          ('output_filter','최종 출력에서 미대응'),('regression','좌표 보정 후 미대응'),
          ('class_score','차량 점수 부족'),('proposal','근접한 첫 제안 없음')]
    for j,tag in enumerate(['N','T']):
        text(485+j*550,303,tag+'    긴 변 '+('960' if j==0 else '1536'),24,GRAY)
    for i,(k,cap) in enumerate(rows):
        y=375+i*60
        text(72,y,cap,24,INK,i==0)
        for j,tag in enumerate(['N','T']):
            x=483+j*550
            v=s[tag].get(k,0)
            c=TEAL if not i else BLUE if i<3 else RUST
            bar(x,y,333,v,n,t,c,21)
            text(x+468,y,f'{v:,}',25,c,True,'rm')
    return im


def transfer(m,t):
    sets=m['public']
    full=sets['public']
    cover=full['cover']['pool']
    boundary=sets['whole']['cover']['pool']
    target=full['original']['pool']
    extra=sets['new']['original']['pool']
    im=frame(4,'다른 사진과 다른 가림에서도 찾았나?',
        '공개 사진의 일대일 마스크 적중률    /    IoU 0.50 이상    /    표본별로 높을수록 좋음',
        '가림과 잘림은 차체의 25~75%가 보이는 경우입니다. 추가 128장은 같은 두 장소에서 파일과 픽셀 중복을 제외한 사진입니다.')
    for j,(name,n) in enumerate([('소형',target['A']['small']),('통제 가림',cover['A']['partial']),
                                ('경계 잘림',boundary['A']['partial']),('추가 소형',extra['A']['small'])]):
        text(350+j*306,294,f'{name}  /  {n:,}',22,GRAY)
    for i,a in enumerate('AVSHNTRJK'):
        y=357+i*49
        col=label(y,a)
        vv=[target[a]['small_rate50'],cover[a]['post50']/cover[a]['partial'],
            boundary[a]['post50']/boundary[a]['partial'],extra[a]['small_rate50']]
        for j,v in enumerate(vv):
            x=350+j*306
            bar(x,y,149,v,1,t,col,15)
            text(x+261,y,f'{100*v:.1f}%',24,col,True,'rm')
    return im


def additions(m,t):
    im=frame(5,'추가한 검출이 놓쳤던 차량과 맞았나?',
          '주 비교 공개 사진    /    새 검출을 정답과 일대일로 대응    /    기존에 맞았던 대상의 재배정은 따로 표시',
          '추가된 검출의 배정 결과입니다. 전체 검출이 다시 배정되면서 생기는 적중 순증과 다를 수 있습니다. 실제 CCTV 차량 ID는 미검증입니다.')
    rows=m['controls']['public']['added']
    for i,(code,name) in enumerate([('RJ','R에 독립 검출 추가'),('SK','S에 독립 검출 추가')]):
        x=68+i*743
        c=rows[code]
        pen.rounded_rectangle((x,292,x+715,744),18,fill=WHITE,outline=LIGHT,width=2)
        text(x+34,350,code[1]+'    '+name,25,INK)
        text(x+666,350,f"{c['issued']:,}건",31,TEAL,True,'rm')
        for j,(k,tag,color) in enumerate([('new_reference','놓쳤던 주석',TEAL),('reassigned','기존 주석',BLUE),
                                         ('not_assigned','미배정',RUST)]):
            y=436+j*76
            count=c.get(k,0)
            text(x+35,y,tag,24,INK,False)
            bar(x+221,y,280,count,max(1,c['issued']),t,color,20)
            text(x+665,y,f'{count:,}',27,color,True,'rm')
        text(x+35,678,'놓쳤던 소형 주석에 새로 대응',23,GRAY)
        text(x+666,678,f"{c.get('new_small',0):,}",28,TEAL,True,'rm')
    return im


def decision(m,t):
    im=frame(6,'같은 시점의 위치와 수량 변화까지 맞았나?',
        '현장 세 화면 비교    /    수량 변화는 부호와 크기를 함께 확인    /    D는 과거 이력 방식',
        '평가 가능한 양성 위치 45곳은 좌하 39곳과 우하 6곳입니다. 좌상의 개별 차량 위치를 검증할 자료는 없습니다.')
    for j,s in enumerate(('정확 일치 ↑','증감 적중 ↑','무변화 오판 ↓','세 화면 동시 ↑','위치 근접 ↑')):
        text(419+j*245,304,s,23,GRAY,True,'mm')
    for i,a in enumerate('AMVSNTRJKD'):
        y=354+i*44
        col=label(y,a)
        c=m['field']['site'][a]['all']
        q=38 if a=='D' else m['positions']['all'][a]['near20']
        for j,(v,n) in enumerate([(c['exact'],372),(c['change_hit'],31),(c['stable_wrong'],338),(c['joint'],124),(q,45)]):
            x=419+j*245
            text(x+87,y,f'{v} / {n}',21,col,True,'rm')
            bar(x-96,y,61,v,n,t,RUST if j==2 else col,9)
    return im


def main():
    data=(D/'metrics.json').read_bytes()
    m=json.loads(data)
    m['controls']=json.loads((D/'contrasts.json').read_bytes())
    assert hashlib.sha256(data).hexdigest()==json.loads((D/'checks.json').read_bytes())['metrics']==m['controls']['metrics']
    p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1600x900','-pix_fmt','rgb24','-r',str(FPS),
       '-i','pipe:0','-an','-c:v','libx264','-threads','4','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(D/'PDG01.mp4')],stdin=subprocess.PIPE)
    try:
        for fn in (panels,conflicts,funnel,transfer,additions,decision):
            im=fn(m,1)
            im.save(D/(fn.__name__+'.png'))
            buf=im.tobytes()
            for i in range(LEN*FPS):
                p.stdin.write(buf if i>=FPS else fn(m,1-(1-(i+1)/FPS)**3).tobytes())
    finally:
        p.stdin.close()
        status=p.wait()
    assert status==0


if __name__=='__main__':
    main()
