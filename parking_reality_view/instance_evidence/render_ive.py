"""Render the two verified scorecards and diagnostics without loading pixels, models or case files."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import math
import os
import subprocess
from PIL import Image,ImageDraw,ImageFont

OUT=Path(__file__).resolve().parents[1]/'reports/instance-evidence'
BASE='#f3f6f6'
INK='#152c3a'
SLATE='#39596b'
MUTED='#627884'
ACCENT='#007563'
DARK='#113547'
WARN='#b1442b'
LINE='#cedbde'
FILL='#dee6e8'
PALE='#ddf4ee'
SIZE=(1600,900)
SEQ=('A','M','V','X','H','B','U','S')
DUR=8
FPS=12
CAMS=('top_left','bottom_left','bottom_right')
TITLE=dict(A='기존 분할',M='겹침 억제',V='차체 대조',X='대형 960',H='대형 1536',B='상자 보완',U='윤곽 보완',S='선별 보완')
RGB=dict(A='#667b89',M='#886136',V='#265e9d',X='#715080',H='#715080',B='#455662',U='#427c87',S=ACCENT)


@lru_cache(None)
def ft(sz,b):
    return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts'/('malgunbd.ttf' if b else 'malgun.ttf')),sz)


def txt(x,y,value,sz=27,ink=INK,b=True,align='lm',width=1450):
    s=str(value)
    while sz>16 and d.textlength(s,font=ft(sz,b))>width:
        sz-=1
    assert d.textlength(s,font=ft(sz,b))<=width,(s,width)
    d.text((x,y),s,font=ft(sz,b),fill=ink,anchor=align)


def rule(y,x=74,x2=1526):
    d.line((x,y,x2,y),width=2,fill=LINE)


def canvas(page,subject,title,cap,footer):
    global d
    im=Image.new('RGB',SIZE,BASE)
    d=ImageDraw.Draw(im)
    d.rectangle((0,0,17,900),fill=ACCENT)
    txt(75,53,'PARKING    /    IVE01     •     '+subject,23,ACCENT)
    txt(1525,53,f'0{page}   /   06',24,SLATE,True,'rm')
    txt(73,131,title,49)
    txt(76,201,cap,26,SLATE,False)
    rule(246)
    rule(796)
    txt(75,844,footer,23,SLATE,False)
    return im


def label(a,y):
    txt(75,y,a,30,RGB[a])
    txt(132,y,TITLE[a],24,INK,False)


def bar(x,y,w,val,total,color,t,height=16):
    span=max(0,min(1,val/total))
    d.rectangle((x,y-height//2,x+w,y+height//2),fill=FILL)
    if span:
        d.rectangle((x,y-height//2,x+round(w*span*t),y+height//2),fill=color)


def camera(m,t):
    im=canvas(1,'세 화면 현장 검증','어느 화면에서 차량 수 오차가 줄었나?',
           '원본 영상 20분 30초    /    카메라별 124시점    /    평균 절대 오차(MAE)는 작을수록 좋음',
           'A에서 V는 중복 후보의 대표를 선택합니다. V에서 S는 작은 차체와 부분 노출 후보를 보완합니다. 실제 시설 고유 수는 미검증입니다.')
    data=m['field']['R']['scores']
    top=math.ceil(max(data[a]['camera'][k]['mae'] for a in SEQ for k in CAMS)*2)/2
    for j,k in enumerate(('좌상  ·  대','좌하  ·  대','우하  ·  대','평균  ·  대')):
        txt([380,728,1076,1422][j],294,k,24,SLATE)
    for i,a in enumerate(SEQ):
        y=357+i*55
        if a in 'VS':
            d.rounded_rectangle((60,y-24,1540,y+24),9,fill=PALE)
        label(a,y)
        for j,k in enumerate(CAMS):
            avg=data[a]['camera'][k]['mae']
            x=380+j*348
            bar(x,y,183,avg,top,RGB[a],t,15)
            txt(x+289,y,f'{avg:.3f}',25,INK,True,'rm')
        txt(1500,y,f"{data[a]['all']['mae']:.3f}",28,RGB[a],True,'rm')
    return im


def overlap(m,t):
    im=canvas(2,'차체 중복','좌하에서 두 번 잡힌 듯한 78건을 다시 대조했습니다',
         '검출 상자는 덜 겹치고 차체 마스크는 많이 겹친 이전 사례    /    같은 차량의 반복 관측 포함',
         '결과는 관측 가설입니다. 차량별 현장 정답이 없고 두 해상도가 같은 가중치를 사용하므로 실제 중복 여부를 확정하지 않습니다.')
    detail=m['field']['R']['old_overlap']['bottom_left']
    rows=[('representative','대표 한 건만 표시',ACCENT),('two','서로 다른 차체 지지','#265e9d'),
          ('multiple','여러 후보가 얽혀 유지','#7b5b93'),('unknown','근거 부족으로 유지',MUTED)]
    assert sum(detail.get(k,0) for k,name,color in rows)==detail['candidates']==78
    txt(75,309,'중복 판정 과정',25,SLATE)
    for j,(k,name,color) in enumerate(rows):
        y=398+94*j
        v=detail.get(k,0)
        txt(75,y,name,26,INK,False)
        bar(407,y,358,v,78,color,t,21)
        txt(854,y,v,32,INK,True,'rm')
    d.rounded_rectangle((923,293,1526,747),20,fill=DARK)
    txt(974,357,'좌하 화면 과다 집계',27,'#b5e8d9')
    for j,a in enumerate(('A','M','V','S')):
        y=444+j*74
        txt(974,y,a+'    '+TITLE[a],26,'white')
        total=m['field']['R']['scores'][a]['camera'][CAMS[1]]['over']
        txt(1470,y,f'{total} / 124',31,'white',True,'rm')
    return im


def added(m,t):
    info=m['diag']['box_field']['top_left']
    pool=m['diag']['box_public']
    total=info['all']['n']
    high=['50_to_60','gt60']
    overlap=sum(info[k]['n'] for k in high)
    public=sum(pool[k]['n'] for k in high)
    newer=sum(pool[k]['assigned_new_target'] for k in high)
    im=canvas(3,'좌상 추가 검출','수량이 맞아져도 새 차량을 찾았을까요?',
          '상자 기준 B가 V에 추가한 좌상 검출    /    기존 차체 중 가장 많이 겹친 마스크와 비교    /    사후 진단',
          '공개 자료와 현장의 분포가 다릅니다. 현장에서 마스크가 크게 겹쳤다는 사실만으로 중복 검출을 확정할 수 없습니다.')
    d.rounded_rectangle((75,300,563,745),22,fill=DARK)
    txt(119,364,'좌상  ·  추가 검출',25,'#b5e8d9')
    txt(119,468,f'{total}건',66,'white')
    txt(119,583,'소형 조건을 충족한 검출',24,'#b5e8d9')
    txt(119,663,f"{info['all']['small_cue']}건",45,'white')
    txt(633,334,'기존 차체와 마스크 IoU 0.50 이상',29,INK)
    bar(634,418,555,overlap,total,WARN,t,27)
    txt(1507,418,f'{overlap} / {total}',38,WARN,True,'rm')
    v,b=[m['field']['R']['scores'][a]['camera']['top_left']['mae'] for a in 'VB']
    txt(634,483,f'전체 124시점의 차량 수 MAE는 {v:.3f}대에서 {b:.3f}대로 감소',23,SLATE,False)
    rule(540,634,1510)
    txt(634,599,'공개 사진  ·  같은 겹침 조건에서 새 주석에 대응',25,INK)
    bar(634,686,555,newer,public,ACCENT,t,27)
    txt(1507,686,f'{newer} / {public}',38,ACCENT,True,'rm')
    return im


def visibility(m,t):
    park=m['public']['photos']['pool']
    covered=m['public']['controlled']['pool']
    edges=m['extra']['camera_boundary']['pool']
    im=canvas(4,'소형 및 부분 노출','작은 차량과 일부만 드러난 차량을 얼마나 찾았나?',
           '공개 주차장 주석과 일대일로 맞는 차체 비율    /    마스크 IoU 0.50 이상    /    높을수록 좋음',
           '가림은 수직 막대를 넣은 시험입니다. 잘림은 다른 두 주차장의 사진을 잘랐습니다. 두 시험 모두 차체의 25~75%가 남은 경우를 셉니다.')
    for j,(label0,v) in enumerate([('원래 작은 차량',park['A']['small']),('통제 가림',covered['A']['partial']),('화면 잘림',edges['A']['partial'])]):
        txt(382+j*390,300,f'{label0}  ·  {v:,}건',24,SLATE)
    for i,a in enumerate(('A','V','X','H','U','S')):
        y=385+i*69
        label(a,y)
        vals=[park[a]['small_rate50'],covered[a]['partial_rate'],edges[a]['post50']/edges[a]['partial']]
        for j,v in enumerate(vals):
            x=382+390*j
            bar(x,y,213,v,1,RGB[a],t)
            txt(x+329,y,f'{v*100:.1f}%',28,INK,True,'rm')
    return im


def risk(m,t):
    im=canvas(5,'검출 누락','기존 방식이 놓친 작은 차량은 어느 단계에서 남았나?',
           '세 주차장 합산    /    V에서 놓친 소형 차량을 S의 결정 단계별로 분해    /    단위는 주석 건수',
           '고해상도 H에서 찾은 차량도 기존 마스크와의 충돌 때문에 보류될 수 있습니다. 정답 한 건을 여러 검출이 중복 적중할 수 없습니다.')
    z=m['diag']['loss_partition']['pool']['small']
    items=[('recovered','선별 보완으로 새로 적중',ACCENT),('no_H_mask50','고해상도에도 대응 윤곽 부족',WARN),
           ('pixel_conflict','차체 겹침 검사에서 제외',MUTED),('outside_cues','소형·가림·경계 기준 밖',MUTED),
           ('shared_assignment','다른 대상과의 일대일 배정',MUTED)]
    d.rounded_rectangle((75,300,527,738),22,fill=DARK)
    txt(121,377,'기존 V의 누락',27,'#b5e8d9')
    txt(121,471,f"{z['missing_V']:,}건",59,'white',width=360)
    txt(121,584,f"전체 소형 {z['total']:,}건",27,'white',False)
    txt(121,646,'기준 면적 1,024px 미만',23,'#c1d4de',False)
    for j,(k,name,color) in enumerate(items):
        y=339+j*90
        v=z.get(k,0)
        txt(599,y,name,24,INK,True,width=350)
        bar(967,y,364,v,z['missing_V'],color,t,23)
        txt(1505,y,f'{v:,}',29,INK,True,'rm')
    return im


def comparison(m,t):
    im=canvas(6,'계수와 위치','실제 수량 변화를 놓치지 않았나?',
        '현장 10초 간격 변화량을 부호까지 비교    /    위치는 별도 점유 양성 45건에서 20픽셀 근접 확인',
        '세 화면에서 동시에 맞는 대수, 차량별 위치, 시설 전체 고유 수는 서로 다른 검증입니다. 운영 프로그램은 변경하지 않았습니다.')
    data=m['field']['R']['scores']
    for i,cap in enumerate(('MAE (대) ↓','증감 적중 ↑','무변화 오판 ↓','세 화면 동시 ↑','위치 근접 ↑')):
        txt(414+243*i,304,cap,23,SLATE,True,'mm')
    for i,a in enumerate(('A','M','V','H','S','D')):
        y=385+i*68
        if a=='D':
            txt(75,y,'D',30,SLATE)
            txt(132,y,'과거 이력',24,INK,False)
            x=m['field']['prior_D']['all']
            q=m['prior_point20']
        else:
            label(a,y)
            x=data[a]['all']
            q=m['position']['all'][a]['near20']
        vals=[(x['mae'],2),(x['change_hit'],x['changes']),(x['stable_wrong'],x['stable']),
              (x['joint'],x['times']),(q,m['position']['all']['A']['positive'])]
        for j,(v,k) in enumerate(vals):
            center=414+243*j
            txt(center,y,f'{v:.3f}' if not j else f'{v} / {k}',26,INK,True,'mm')
            if j:
                bar(center-76,y+24,152,v,k,WARN if j==2 else SLATE,t,5)
    return im


def main():
    data=(OUT/'metrics.json').read_bytes()
    m=json.loads(data)
    m['prior_point20']=json.loads((OUT.parent/'matched-heads/metrics.json').read_bytes())['points']['prior_D']['near20']
    m['diag']=json.loads((OUT/'opportunity.json').read_bytes())
    assert hashlib.sha256(data).hexdigest()==json.loads((OUT/'checks.json').read_bytes())['metrics_sha256']==m['diag']['metrics_sha256']
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-s','1600x900','-pix_fmt','rgb24','-r',str(FPS),
         '-i','pipe:0','-an','-c:v','libx264','-threads','4','-crf','18','-pix_fmt','yuv420p','-movflags',
         '+faststart',str(OUT/'IVE01.mp4')]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for fn in (camera,overlap,added,visibility,risk,comparison):
            im=fn(m,1)
            im.save(OUT/(fn.__name__+'.png'))
            still=im.tobytes()
            for i in range(FPS*DUR):
                p.stdin.write(still if i>=FPS else fn(m,1-(1-(i+1)/FPS)**3).tobytes())
    finally:
        p.stdin.close()
        status=p.wait()
    assert status==0


if __name__=='__main__':
    main()
