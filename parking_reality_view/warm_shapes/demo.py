from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/warm-shapes'
def main():
 r=json.loads((O/'summary.json').read_bytes());f=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());fonts={i:ImageFont.truetype(str(f),i) for i in (17,20,24,29)};p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'WPS01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#122334');d=ImageDraw.Draw(im)
    def txt(x,y,s,k=20,c='#e0e9e8'):d.text((x,y),s,font=fonts[k],fill=c)
    txt(32,25,'WPS01  |  Who pays for the first frame?',29);txt(32,79,'Fresh local process; same 6 vehicle crops. Median of three runs per policy.')
    field,title,unit=('first','After model setup, the first real image','ms') if i<100 else ('total','From process launch to first result, including preparation','ms');txt(32,141,title,24);mx=max(z[field] for z in r['by'].values())
    for j,(arm,lab) in enumerate((('O','No warm-up'),('S','Square only'),('D','Square + wide'))):
        y=216+j*75;v=r['by'][arm][field];txt(33,y,lab);d.rounded_rectangle((225,y,225+max(3,450*v/mx),y+25),5,fill=['#b2c7db','#82bfba','#efbd6a'][j]);txt(696,y,f'{v:,.1f} {unit}')
    txt(32,475,f'Identical rounded box outputs: {r["match"]}/36 comparisons. Desktop GPU; not camera or Jetson throughput.',17,'#abcbce')
    if i==120:im.save(O/'WPS01.png')
    p.stdin.write(im.tobytes())
 p.stdin.close();assert not p.wait()
if __name__=='__main__':main()

