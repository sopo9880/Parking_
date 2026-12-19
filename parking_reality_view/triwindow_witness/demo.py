"""Entirely generated vehicle symbols: never opens source pictures, boxes, or samples."""
from pathlib import Path
import subprocess,json
from PIL import Image,ImageDraw,ImageFont
from storage import REPORT,read
fontfile=next(p for p in [Path('C:/Windows/Fonts/malgun.ttf'),Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')] if p.is_file())
def render():
    data=read(REPORT/'aggregate.json'); n=data['focus']['pair']; bb=data['site']['late']['D']['total'];ww=data['site']['late']['W']['total']
    fonts={s:ImageFont.truetype(str(fontfile),s) for s in [17,20,22,24,32,38]}
    def frame(k):
        im=Image.new('RGB',(960,540),'#081823');d=ImageDraw.Draw(im)
        def txt(x,y,msg,s=22,col='#f4f7f5'):d.text((x,y),msg,font=fonts[s],fill=col)
        txt(38,24,'TWW01   /   합성 시연',20,'#74cdb2')
        phase=min(k//48,2)
        txt(38,70,['같은 상자를 두 번 세지 않는다','두 차량을 각각 지지하는가?','현장 기록과 모델 관측을 구분한다'][phase],38)
        d.rounded_rectangle((38,145,590,455),20,fill='#183341')
        for x in (78,238,398):d.line((x,179,x+90,413),fill='#43606b',width=3)
        def car(x,y,w,h,fill):
            d.rounded_rectangle((x,y,x+w,y+h),h//4,fill=fill)
            d.rounded_rectangle((x+w//4,y+6,x+w*3//4,y+h-6),5,fill='#152832')
        car(135,250,220,85,'#8fb6bc')
        if phase:car(306,296,94,36,'#eec677')
        d.rectangle((124,232,369,351),outline='#69e4c0',width=4)
        if phase:d.rectangle((299,286,409,344),outline='#ffbe5b',width=4)
        else:d.rectangle((129,238,374,357),outline='#ffbe5b',width=3)
        txt(62,404,'설명용 가상 배치 · 실제 영상이 아님',17,'#c5d5d5')
        if phase==0: lines=['전체·확대 검출이','같은 큰 차만 가리키면','두 대라는 근거는 없다.']
        elif phase==1:lines=['작은 위치와 큰 위치에','서로 다른 전체창 상자,','작은 위치에 확대창 지지.']
        else:lines=[f'별도 두 상자 지지: {n}/52',f'후반 오변경 D {bb["spurious"]} → W {ww["spurious"]}', '차량의 실제 존재는 미확인.']
        for j,s in enumerate(lines):txt(615,205+52*j,s,20,'#e8eeec')
        txt(38,484,f'0{phase+1} / 03   |   화면의 차량 수 ≠ 시설 고유 차량 수',20,'#b3c9cb')
        return im
    frame(116).save(REPORT/'diagram.png')
    out=REPORT/'TWW01.mp4'
    cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','12','-i','pipe:0','-c:v','libx264','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(out)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for k in range(144):proc.stdin.write(frame(k).tobytes())
    proc.stdin.close();assert proc.wait()==0
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames,duration,codec_name','-of','json',str(out)]))['streams'][0]
    assert int(probe['nb_read_frames'])==144 and float(probe['duration'])==12 and probe['width']==960 and probe['height']==540
    subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(out),'-f','null','-'],check=True)
    print(probe)
if __name__=='__main__':render()

