from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/cycle-training'
def main():
 f=next(p for p in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if p.exists());h,b=[ImageFont.truetype(str(f),n) for n in (32,21)];out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'CYT01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#142631');d=ImageDraw.Draw(im);txt=lambda x,y,v,font=b,col='#edf2ed':d.text((x,y),v,font=font,fill=col)
  txt(32,22,'CYT01  |  A six-read timetable learned from the past',h);txt(32,83,'Holdout, eight-second budget. Camera group 2 / 3 / 4.')
  for j,(name,seq,color) in enumerate([('Fixed cycle',[2,3,4,2,3,4],'#8ac9b9'),('Learned cycle',[2,3,4,3,2,3],'#e6b471')]):
   y=160+88*j;txt(35,y,name)
   for k,c in enumerate(seq):x=313+k*85;d.rounded_rectangle((x,y-7,x+60,y+40),6,fill=color if k<=t//10 else '#3f5661');txt(x+23,y,str(c),b,'#18303b')
  txt(34,355,'Camera 4 sightings: 55 / 93 to 25 / 93',h,'#e6b471')
  txt(34,429,'Four-triple pooled sightings: 684 to 696. The total hides a local loss.')
  txt(34,482,'Synthetic diagram of the frozen timetable, not CCTV footage.')
  if t==152:im.save(O/'CYT01.png')
  out.stdin.write(im.tobytes())
 out.stdin.close();assert out.wait()==0
if __name__=='__main__':main()
