from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/street-pole-transfer'
def main():
 font=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());hf,bf,sf=[ImageFont.truetype(str(font),n) for n in (32,22,18)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'SPT01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#18303a');d=ImageDraw.Draw(im);tx=lambda x,y,v,f=bf:d.text((x,y),v,font=f,fill='#f9f4df');tx(32,22,"SPT01   |   Learn the pole class directly",hf)
  tx(32,83,'Same 101-frame drive, same reference labels. What changed when the model saw road scenes?')
  for j,(name,value) in enumerate([('General model at 512',0.10),('Road model at 512',14.53),('Road model at 1024',24.31)]):
   y=170+68*j;tx(45,y,name);d.rectangle((380,y+4,382+int(15*value*min(1,t/68)),y+26),fill=['#839ba0','#acc9a9','#cfad85'][j]);tx(835,y,f'{value:.2f}%')
  tx(45,393,'Pole IoU improves; at 1024, recall is still just 28.38% on the separate drive.')
  tx(45,452,'Median time rises from 19.61 to 79.24 ms. No deployment or clearance claim.',sf)
  if t==139:im.save(O/'SPT01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
