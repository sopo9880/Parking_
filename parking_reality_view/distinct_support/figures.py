"""Read only aggregate tables, never photos, footage or individual observations."""
from functools import lru_cache
from pathlib import Path
import os
import hashlib
import json
import subprocess
from PIL import Image, ImageDraw, ImageFont

OUTPUT=Path(__file__).resolve().parents[1]/'reports/distinct-support'
INK='#112d46'
SLATE='#486174'
GRAY='#dce6eb'
BG='#f7fafb'
WHITE='#ffffff'
BLUE='#32679a'
GREEN='#00706b'
RED='#ae4820'
FPS=12
SECONDS=8


@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts'/('malgunbd.ttf' if bold else 'malgun.ttf')),size)


def text(x,y,value,size=26,color=INK,bold=True,anchor='lm',width=1460):
    f=font(size,bold)
    while pen.textlength(str(value),font=f)>width and size>17:
        size-=1
        f=font(size,bold)
    assert pen.textlength(str(value),font=f)<=width, str(value)
    pen.text((x,y),str(value),fill=color,font=f,anchor=anchor)


def base(n,subject,title,note,foot):
    global pen
    frame=Image.new('RGB',(1600,900),BG)
    pen=ImageDraw.Draw(frame)
    pen.rectangle((0,0,1600,9),fill=GREEN)
    text(65,62,'DSA01     /     '+subject,23,GREEN)
    text(1535,62,f'{n:02d}    /    06',23,SLATE,True,'rm')
    text(64,135,title,47)
    text(66,211,note,25,SLATE,False)
    pen.line((65,251,1535,251),fill=GRAY,width=2)
    pen.line((65,791,1535,791),fill=GRAY,width=2)
    text(66,842,foot,24,SLATE,False)
    return frame


def bar(x,y,w,v,n,progress,color):
    assert 0<=v<=n and n>0
    pen.rectangle((x,y-8,x+w,y+8),fill=GRAY)
    if v and progress:
        pen.rectangle((x,y-8,x+max(1,round(progress*w*v/n)),y+8),fill=color)


def board(rows,t):
    count=len(rows)
    for i,(label,value,n,desc,tint) in enumerate(rows):
        y=260+int(516*(i+.5)/count)
        if not i%2:
            pen.rounded_rectangle((64,y-38,1536,y+38),radius=9,fill=WHITE)
        text(87,y,label,26,INK,width=344)
        bar(455,y,452,value,n,t,tint)
        text(1130,y,f'{value:,} / {n:,}',27,tint,True,'rm',205)
        text(1172,y,desc,22,SLATE,False,width=342)


def support(m,s,c,t):
    a=m['field']['cases']['bottom_left']['old']
    b=c['all_unfiltered']['bottom_left']['old']
    n=a['n']
    v=base(1,'좌하    ·    겹침 의심 쌍','좌하에서 두 차체를 따로 지지하는 근거는 얼마나 남나',
           '64시점의 겹친 78쌍을 다시 검사했다. 같은 차량이 여러 시점에 포함될 수 있다.',
           '두 부분을 구별하지 못한 경우에도 두 검출을 임의로 하나로 합치지 않았다.')
    board([('양쪽에 다른 픽셀 존재',b['both_raw'],n,'겹친 부분을 빼고 비교',BLUE),
           ('두 쪽에 내부 면적 존재',a['cores'],n,'3×3 블록이 양쪽에 남음',BLUE),
           ('기존 방식의 두 차체 지지',a['present_dual'],n,'YOLO의 세 출력 중 하나',GREEN),
           ('다른 모델의 두 차체 지지',a['independent_dual'],n,'별도 분할기의 자체 검출',GREEN),
           ('다른 모델의 잔여부 구별',a['independent_distinct'],n,'두 쪽에 서로 다른 근거',RED),
           ('직전 2초에 구별 반복',a['before_distinct'],a['before_n'],'같은 출력에서 연속 두 번',RED)],t)
    return v


def cluster(m,s,c,t):
    q=m['field']['cases']['top_left']['B_high']
    n=q['n']
    a=c['all_unfiltered']['top_left']['B_high']
    v=base(2,'좌상    ·    위치 반복','117건의 추가 관측이 한 기준 윤곽 주변에 몰렸다',
           '추가 마스크와 기존 마스크의 합집합을 비교했다. 각 행은 같은 후보에 대한 서로 다른 질문이다.',
           '한 기준과의 겹침은 관측의 반복을 보여 준다. 고유 차량 및 주차면 개수는 알 수 없다.')
    board([('한 기준 윤곽과 겹침',q['max_at_one'],n,'합집합끼리 IoU 0.50 이상',BLUE),
           ('양쪽에 다른 픽셀 존재',a['both_raw'],n,'경계 차이 포함',BLUE),
           ('두 쪽에 내부 면적 존재',q['cores'],n,'3×3 블록이 양쪽에 남음',RED),
           ('같은 한 차체 지지 반복',q['before_single'],q['before_n'],'직전 2초의 같은 위치',GREEN),
           ('같은 한 차체 지지 반복',q['distant_before_single'],q['distant_before_n'],'약 60초 전의 같은 위치',GREEN),
           ('두 차체 지지 반복',q['before_dual'],q['before_n'],'직전 2초의 같은 위치',RED)],t)
    return v


def trade(m,s,c,t):
    z=m['public']['observed']['A']
    v=base(3,'공개 사진    ·    663쌍','한 주석에 대한 이중 반응과 두 주석에 대한 지지가 함께 줄었다',
           '두 주석이 각각 대응한 쌍과 한 마스크 주석을 공유한 쌍을 구분했다. 나머지 182쌍은 두 집단에서 제외했다.',
           '복제 대조는 같은 마스크 두 장으로도 기존 두 차체 조건이 성립하는지 묻는다. 실제 오검출률은 아니다.')
    for i,(key,label) in enumerate([('two','두 주석이 각각 대응'),('shared','한 주석만 공유')]):
        b=z[key]
        x=65+750*i
        pen.rounded_rectangle((x,277,x+718,766),15,fill=WHITE)
        text(x+30,331,label,32,INK)
        text(x+680,331,f"{b['n']}쌍",28,SLATE,True,'rm')
        for j,(k,title,color) in enumerate([('present_dual','기존 두 차체 지지',BLUE),
                            ('present_distinct','잔여부까지 구별',GREEN),('present_clone','복제 대조에서도 반응',RED)]):
            y=426+112*j
            text(x+32,y,title,24)
            text(x+680,y,f"{b[k]} / {b['n']}",28,color,True,'rm')
            bar(x+32,y+38,645,b[k],b['n'],t,color)
    return v


def location(m,s,c,t):
    v=base(4,'좌상    ·    과거 작은 위치 가설','평가 시점 사이에서도 별도 작은 상자는 확인되지 않았다',
           '과거 모델의 참조 위치가 있는 구간을 2 Hz로 확인했다. 10초 표본 52장과 그 사이 969장을 구분했다.',
           '작은 위치와 큰 위치는 모두 과거 모델의 가설이다. 작은 차량이 없다는 증거로 사용하지 않는다.')
    for i,(slug,title,bar_color) in enumerate([('grid','기존 10초 표본',BLUE),('between','나머지 2 Hz 표본',GREEN)]):
        x=390+580*i
        text(x+256,304,title,26,bar_color,True,'mm')
        for row,(name,label) in enumerate([('SE','기본 분할 960'),('X','대형 분할 960'),('H','대형 분할 1536'),('S','마스크 보완')]):
            z=m['field']['small_location'][name][slug]
            y=388+91*row
            if not i:
                text(84,y,label,27)
            bar(x,y,276,z['large'],z['n'],t,bar_color)
            text(x+492,y,f"큰 위치  {z['large']} / {z['n']}",23,bar_color,True,'rm')
        text(x+246,738,'작은 위치        모든 방식 0건',25,RED,True,'mm')
    return v


def extra(m,s,c,t):
    v=base(5,'DSA01-S    ·    소형 검출 재확인','10초 평가 간격 사이에 나타난 후보까지 재확인했다',
           '세 화면에서 S가 더한 후보가 있는 패널 385장만 대조했다. 보조 검출기가 기존 차체와 분리된 추가 마스크를 찾았는지 봤다.',
           '두 모델의 합의와 실제 차량 정답을 구분한다. 별도 보조 검사로 기존 대수는 바뀌지 않는다.')
    rows=[]
    for code,name in [('top_left','좌상'),('bottom_left','좌하'),('bottom_right','우하')]:
        for key,kind,color in [('all','추가 후보 전체',BLUE),('small','소형 조건 충족',GREEN)]:
            q=s['field']['panel'][code][key]
            rows.append((name+'    '+kind,q['separate'],q['n'],f"단순 겹침 {q['direct']}건",color))
    board(rows,t)
    return v


def transfer(m,s,c,t):
    v=base(6,'DSA01-S    ·    공개 사진','두 검출기의 일치를 필수로 요구하면 무엇을 잃는가',
           '막대는 S에 더한 후보 중 T도 기존 차체와 분리해 지지한 비율이다. 각 집단의 원래 주석 대응을 고정했다.',
           '새 소형 적중이 사라지면 무조건적인 제외 규칙을 채택하지 않는다. 미대응은 오검출이 확정된 경우와 구분한다.')
    rows=[]
    for ds,name in [('public','본 비교'),('new','추가 128장')]:
        for key,lab,color in [('fresh','새 주석 적중',BLUE),('small_truth','그중 소형 적중',GREEN),('unmatched','주석 미대응',RED)]:
            q=s[ds][key]
            rows.append((name+'    '+lab,q['separate'],q['n'],f"제외될 후보  {q['unmatched']:,}건",color))
    board(rows,t)
    return v


def main():
    raw=(OUTPUT/'metrics.json').read_bytes()
    m=json.loads(raw)
    s=json.loads((OUTPUT/'supplement.json').read_bytes())
    c=json.loads((OUTPUT/'checks.json').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==c['metrics']==s['metrics']
    assert all(not y['small'] for section in m['field']['small_location'].values() for y in section.values())
    movie=OUTPUT/'DSA01.mp4'
    args=['ffmpeg','-v','error','-y','-f','rawvideo','-s','1600x900','-pix_fmt','rgb24','-r',str(FPS),'-i','pipe:0',
          '-an','-c:v','libx264','-threads','4','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(movie)]
    proc=subprocess.Popen(args,stdin=subprocess.PIPE)
    try:
        for fun in (support,cluster,trade,location,extra,transfer):
            image=fun(m,s,c,1.)
            image.save(OUTPUT/(fun.__name__+'.png'))
            buf=image.tobytes()
            for i in range(FPS*SECONDS):
                proc.stdin.write(buf if i>=FPS else fun(m,s,c,1-(1-(i+1)/FPS)**3).tobytes())
    finally:
        proc.stdin.close()
        status=proc.wait()
    assert status==0


if __name__=='__main__':
    main()
