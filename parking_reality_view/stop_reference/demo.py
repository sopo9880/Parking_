from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/stop-reference'
def main():
 r=json.loads((O/'measurements.json').read_bytes());f=next(Path(v) for v in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(v).exists());fs={i:ImageFont.truetype(str(f),i) for i in (16,19,24,30)};p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'DSR01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#17283b');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#e9f1eb'):d.text((x,y),s,font=fs[n],fill=c)
    tx(32,22,'DSR01  |  What counts as a stop?',30);tx(32,86,'Observed trajectories' if i<100 else 'Controlled motion + 1.5 cm position noise',24,'#9bd8c7');tx(32,150,'Definition');tx(471,150,'Complete spells' if i<100 else 'True stopped ticks');tx(706,150,'5s hidden merges' if i<100 else 'Missed stopped ticks')
    for j,(k,lab) in enumerate((('A','Last 0.04 s'),('T','0.4 s path length'),('N','0.4 s endpoint distance'),('M','Median of 10 step speeds'))):
        y=220+50*j;z=r['real'][k];ss=r['synthetic']['jitter'][k];tx(32,y,lab);tx(493,y,str(z['long'] if i<100 else ss['tp']));tx(722,y,(str(z['merge'])+' / '+str(z['candidate'])) if i<100 else str(ss['fn']))
    tx(32,478,'Arc length and net displacement are different. No human parking label or field CCTV is shown.',16,'#bcd1d3')
    if i==100:im.save(O/'DSR01.png')
    p.stdin.write(im.tobytes())
 p.stdin.close();assert not p.wait()
if __name__=='__main__':main()

