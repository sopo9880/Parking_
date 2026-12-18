from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/change-direction'
def main():
 font=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());hf,bf,sf=[ImageFont.truetype(str(font),n) for n in (32,22,18)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'PCD01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#18303a');d=ImageDraw.Draw(im);tx=lambda x,y,v,f=bf:d.text((x,y),v,font=f,fill='#f9f4df');tx(32,22,"PCD01   |   Read the direction of occupancy change",hf)
  tx(32,84,'Two original observations, 5 to 15 minutes apart. The diagram is synthetic.')
  for i,(x,name) in enumerate([(71,'Earlier'),(511,'Later')]):
   d.rounded_rectangle((x,155,x+376,310),12,fill='#486268');d.rectangle((x+80,176,x+287,279),outline='#f6cb92',width=3)
   if i:d.rounded_rectangle((x+96,193,x+96+int(171*min(1,t/65)),258),9,fill='#c3916f')
   tx(x,323,name)
  tx(32,400,'PUCPR: 63 of 86 arrivals; 41 of 58 departures detected in the correct direction.')
  tx(32,452,'750 warnings on 8,688 unchanged locations. Accuracy on unchanged sites matters.',sf)
  tx(32,505,'Two endpoint labels do not identify a vehicle, its path, or the time of movement.',sf)
  if t==139:im.save(O/'PCD01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
