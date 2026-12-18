from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/road-connectivity'
def main():
 f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());h,b=[ImageFont.truetype(str(f),n) for n in (32,22)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'RGC01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#182d39');d=ImageDraw.Draw(im);tx=lambda x,y,v,font=b:d.text((x,y),v,font=font,fill='#f4f2eb')
  tx(34,23,'RGC01  |  Can a road continue behind a car?',h);tx(34,81,'Illustration: pass connectivity through the car, but do not paint the car as road.')
  for j,tag in enumerate(['Road mask','Connected road only','Vehicle as a bridge']):
   x=35+j*321;tx(x,152,tag);d.polygon([(x+105,222),(x+160,222),(x+183,277),(x+79,277)],fill=('#7ab5aa' if j==0 or (j==2 and t>=60) else '#405560'));d.polygon([(x+73,291),(x+188,291),(x+240,368),(x+18,368)],fill='#7ab5aa');d.rounded_rectangle((x+60,272,x+196,296),6,fill='#d7a976')
  tx(34,414,'43,740 recovered road pixels; all came from one of two sequences.')
  tx(34,466,'233 photos: 10 improved, 5 worsened and 218 were unchanged.')
  if t==140:im.save(O/'RGC01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
