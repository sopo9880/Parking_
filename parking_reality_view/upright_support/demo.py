from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/upright-support'
def main():
 font=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());hf,bf,sf=[ImageFont.truetype(str(font),n) for n in (32,22,18)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'UPS01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#18303a');d=ImageDraw.Draw(im);tx=lambda x,y,v,f=bf:d.text((x,y),v,font=f,fill='#f9f4df');tx(32,22,"UPS01   |   Separate the support from the lamp",hf)
  tx(32,82,'A streetlight blob includes a head and a stem. Which pixels represent a narrow support?')
  for i,(x,name) in enumerate([(100,'All streetlight pixels'),(565,'Narrow vertical run')]):
   co='#c19d77' if i==0 else '#405861';d.rounded_rectangle((x,145,x+185,185),12,fill=co);d.rectangle((x+147,180,x+161,315),fill='#a7ccad');tx(x,323,name,sf)
  tx(32,396,'Pole recall: 4.75% raw, 6.03% with the narrow stem, 7.97% with the full lamp.')
  d.rectangle((35,455,35+int(580*min(1,t/60)),470),fill='#405b60');d.rectangle((35,455,35+int(35*min(1,t/60)),470),fill='#a7ccad')
  tx(32,504,'The recovered pole pixels do not establish obstacle clearance or floor contact.',sf)
  if t==139:im.save(O/'UPS01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
