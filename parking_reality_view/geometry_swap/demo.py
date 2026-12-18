from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/geometry-swap'
def main():
 f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());h,b=[ImageFont.truetype(str(f),n) for n in (32,22)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'GSW01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#142936');d=ImageDraw.Draw(im);tx=lambda x,y,v,font=b:d.text((x,y),v,font=font,fill='#f0f1e9')
  tx(34,25,'GSW01  |  Same proposals, different edges',h);tx(34,87,'Illustration: moving a box can improve overlap; it cannot add a missing car.')
  for j,u in enumerate(['Original','Geometry swap','Independent detector']):
   x=38+j*322;tx(x,152,u);d.rounded_rectangle((x+30,234,x+120,279),12,fill='#73a19a');d.rounded_rectangle((x+149,234,x+239,279),12,fill='#73a19a');off=int((1-min(1,t/60))*15) if j==1 else (15 if j==0 else 0);d.rectangle((x+28+off,230,x+123+off,281),outline='#ffc179',width=4)
   if j==2 and t>=50:d.rectangle((x+146,230,x+242,281),outline='#ffc179',width=4)
  tx(34,344,'Official car-box matches  |  726 public photos',h)
  for j,(name,a,bnum) in enumerate([('IoU 0.50',1367,1372),('IoU 0.75',1262,1287)]):
   y=414+j*50;tx(35,y,name);tx(235,y,f'{a:,} original');tx(503,y,f'{bnum:,} after swap');tx(805,y,f'+{bnum-a}')
  if t==140:im.save(O/'GSW01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
