"""Synthetic-only pixel illustration from aggregate results. No cameras or private sources."""
from pathlib import Path
import subprocess,shutil
from PIL import Image,ImageDraw,ImageFont
from utils import OUT,read
W,H,FPS,FRAMES=960,540,12,144
WHITE='#ecf6ff';MUT='#b2c3d1';TEAL='#4ce1b0';RED='#ff846d';BG='#112031';DARK='#1c3347'
def font(n):
    for q in ('C:/Windows/Fonts/malgun.ttf','/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
        if Path(q).is_file():return ImageFont.truetype(q,n)
    raise RuntimeError('Install a Korean font or configure its local path.')
def frame(i,data):
    im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im)
    F={n:font(n) for n in (15,18,22,26,33,39,54)}
    def txt(pos,t,n=22,c=WHITE):d.text(pos,t,font=F[n],fill=c)
    def card(x,y,X,Y,fill=DARK):d.rounded_rectangle((x,y,X,Y),14,fill=fill)
    def car(x,y,c=TEAL):
        d.rounded_rectangle((x,y,x+100,y+49),11,fill=c);d.rounded_rectangle((x+26,y+6,x+72,y+43),5,fill='#395369');d.line((x+52,y+8,x+52,y+41),fill='#9ec9d1',width=2)
    txt((38,18),'PVT01   /   단일 실험',18,TEAL);txt((727,20),'합성 도식 · 실영상 아님',15,MUT)
    n=i//48;u=(i%48)/47
    txt((38,58),['검출이 사라져도, 차가 사라진 걸까?','같은 자리와 다른 자리를 비교하면','기존 오류 25건을 막고, 32건을 새로 만들었다'][n],33)
    if n<2:
        for side in range(2):
            x=42+side*448;card(x,135,x+415,390)
            txt((x+16,148),'직전 관측' if not side else '현재 관측',18,MUT)
            for yy in (213,300):d.line((x+22,yy,x+391,yy),fill='#405668',width=2)
            for xx in range(3):d.line((x+42+xx*118,214,x+26+xx*118,300),fill='#405668',width=2)
            xx=x+78;yy=234
            if n==0 or side:
                car(xx+int(120*(1-u)) if n==1 and side else xx,yy)
            if n==0 and (not side or i%20<8):d.rectangle((xx-8,yy-8,xx+107,yy+54),outline=RED,width=3)
            if n==1:d.rectangle((xx-8,yy-8,xx+107,yy+54),outline=TEAL,width=3);d.rectangle((x+222,yy-8,x+340,yy+54),outline=MUT,width=2)
            txt((x+18,330),('모델 상자' if not side else '상자만 깜박임') if n==0 else ('초록: 같은 위치   회색: 대칭 대조' if not side else '차가 들어오는 합성 예시'),18)
        txt((44,422),['같은 위치의 밝기 무늬가 유지되면, 상자 소실을 한 관측만 보류합니다.','국소 외관 변화는 관측 신호입니다. 실제 입출차·가림의 정답은 아닙니다.'][n],22)
    else:
        old=data['site']['late']['D']['panels'];new=data['site']['late']['P']['panels']
        for k,(name,v,c) in enumerate([('기존 시간 규칙 D',sum(s['false_change'] for s in old[1:]),MUT),('국소 패치 규칙 P',sum(s['false_change'] for s in new[1:]),RED)]):
            y=158+91*k;txt((48,y),name,22);d.rounded_rectangle((310,y+2,310+int(v*5.6*min(1,.22+u*1.8)),y+36),9,fill=c);txt((847,y-7),str(v),33,c)
        txt((48,362),'후반 하단 두 화면 · 무변화 시 오변경',22,MUT);txt((48,408),'전체 실제 증감 적중 15 → 14 / 31  |  자동 적용하지 않음',26)
    d.line((40,493,920,493),fill='#395369',width=1);txt((40,502),('01  /  03','02  /  03','03  /  03')[n],15,MUT)
    d.line((160,514,160+int((i+1)/FRAMES*755),514),fill=TEAL,width=3)
    return im
if __name__=='__main__':
    data=read(OUT/'aggregate.json');ff=shutil.which('ffmpeg')
    if not ff:raise RuntimeError('FFmpeg required')
    p=subprocess.Popen([ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{W}x{H}','-framerate',str(FPS),'-i','-','-an','-c:v','libx264','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'PVT01.mp4')],stdin=subprocess.PIPE)
    try:
        for i in range(FRAMES):
            im=frame(i,data);p.stdin.write(im.tobytes())
            if i==133:im.save(OUT/'diagram.png')
    finally:p.stdin.close()
    if p.wait():raise RuntimeError('FFmpeg failed')
