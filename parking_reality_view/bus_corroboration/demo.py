from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/bus-corroboration'
def main():
 f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());h,b=[ImageFont.truetype(str(f),n) for n in (32,22)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'BCA01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#182e37');d=ImageDraw.Draw(im);tx=lambda x,y,v,font=b:d.text((x,y),v,font=font,fill='#f2f1e8')
  tx(32,24,'BCA01  |  One detector is not a three-view event',h);tx(32,82,'Illustration: two synchronized votes can support an alert, not a unique identity.')
  for j in range(3):
   x=40+320*j;d.rounded_rectangle((x,152,x+278,298),12,outline='#83a2a9',width=2);tx(x+15,161,'Panel '+str(j+1))
   if j==0 or (j==1 and t>=60) or (j==2 and t>=126):d.rounded_rectangle((x+50,223,x+218,260),7,fill='#d9b072')
  tx(33,340,'Reference-positive groups found: 14 / 14 for all four rules.')
  for j,(a,bn) in enumerate([('Any one panel',228),('Any two panels',4),('Two novel panels',4)]):
   y=397+46*j;tx(34,y,a);d.rectangle((282,y+4,283+int(bn*1.4*min(1,t/65)),y+25),fill='#dcaa80');tx(646,y,str(bn)+' unannotated-group alerts')
  if t==140:im.save(O/'BCA01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
