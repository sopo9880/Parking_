"""Render a wholly invented packet stream; not surveillance footage."""
import os,subprocess,json,shutil,sys
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
from snap import replay
from data import traffic,OUT
W,H,FPS,FRAMES=800,450,20,400
COL=['#67dacc','#ffb46d','#b799ff']
BG='#102333'; WHITE='#f4f6f6';GRAY='#acc1cf';DARK='#1e374b'
@lru_cache(None)
def font(size):
    paths=[os.environ.get('DEMO_FONT',''),'C:/Windows/Fonts/malgun.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']
    for p in paths:
        if p and Path(p).is_file():return ImageFont.truetype(p,size)
    return ImageFont.load_default()
def txt(g,xy,t,s=16,col=WHITE):g.text(xy,t,font=font(s),fill=col)
def start():return Image.new('RGB',(W,H),BG)
def encode(path,render):
    ff=shutil.which('ffmpeg');cmd=[ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart','-threads','2',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(FRAMES):proc.stdin.write(render(i).tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError('encode')
def verify(path):
    cmd=['ffprobe','-v','error','-count_frames','-show_entries','stream=codec_name,width,height,nb_read_frames,r_frame_rate','-of','json',str(path)]
    z=json.loads(subprocess.check_output(cmd))['streams'][0]
    assert int(z['nb_read_frames'])==FRAMES and (z['width'],z['height'])==(W,H)
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'],check=True)
    print(z)
def example():
    # Jitter and broken-clock examples deliberately have the same delivery.
    data={}
    for mode in ('jitter','clock'):
        ev,truth=traffic(77,mode,170);data[mode]=(dict(replay(ev,170)),truth)
    def frame(i):
        im=start();g=ImageDraw.Draw(im)
        section=i//200;method=('jitter','clock')[section];tt=31+(i//4)%50+(60 if section else 0)
        rr,truth=data[method];txt(g,(24,12),'SC01  |  세 카메라, 한 시점',26)
        txt(g,(25,55),['01   지연·순서 뒤바뀜  /  같은 시계','02   같은 전달 조건  /  카메라 2의 시계 -0.8초'][section],20,COL[section])
        for j,m in enumerate('NB'):
            y=102+j*137;g.rounded_rectangle((20,y,780,y+122),9,fill=DARK)
            txt(g,(35,y+8),('N  카메라별 최신','B  시각 차이 1틱 이내')[j],18)
            pair=rr[tt][m]
            if pair is None:txt(g,(40,y+55),'유보: 맞는 세 프레임 없음',18,COL[1]);continue
            stamps=[z[0] for z in pair];real=[truth[z[1]] for z in pair]
            txt(g,(365,y+9),f'표시 시차 {max(stamps)-min(stamps)}틱   실제 시차 {max(real)-min(real)}틱',16)
            for c,r in enumerate(real):
                yy=y+44+c*23;px=230+int(30*(r-tt+8))+int((tt%17)*4)
                txt(g,(45,yy-5),f'카메라 {c+1}   표시 {stamps[c]:03}',13,COL[c]);g.line((210,yy+5,747,yy+5),fill='#486070')
                g.rounded_rectangle((px,yy-2,px+27,yy+10),3,fill=COL[c]);g.ellipse((px+3,yy+9,px+8,yy+14),fill=BG)
        txt(g,(24,387),'같은 가상 차량의 관측 위치입니다. 시계가 틀리면 표시 시차가 작아도 실제 위치가 다릅니다.',16)
        txt(g,(24,418),'합성 예시 · 실제 CCTV 아님     |     1틱 = 0.2초',13,GRAY)
        return im
    return frame
if __name__=='__main__':
    p=OUT/'SC01.mp4'
    if sys.argv[1]=='render':
        fr=example();fr(275).save(OUT/'SC01.png');encode(p,fr)
    verify(p)
