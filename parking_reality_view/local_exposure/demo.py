from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/local-exposure'
def main():
 font=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());hf,bf,sf=[ImageFont.truetype(str(font),n) for n in (32,22,18)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'LXC01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#18303a');d=ImageDraw.Draw(im);tx=lambda x,y,v,f=bf:d.text((x,y),v,font=f,fill='#f9f4df');tx(32,22,"LXC01   |   A brightness correction that did not help",hf)
  tx(32,83,'Use the surrounding ring to normalize the two images. Does it prevent false changes?')
  for x,name in [(52,'Before'),(540,'After')]:
   d.rectangle((x,146,x+383,300),fill=('#5c736e' if x<100 else '#80978a'));d.rectangle((x+77,173,x+300,270),fill='#324b50',outline='#dfc8a1',width=3);tx(x,315,name)
  tx(32,376,'False change alarms on stable positions: no correction vs local correction')
  for j,(label,old,new) in enumerate([('PUCPR',387,439),('UFPR04',18,21)]):
   y=430+45*j;tx(40,y,label);tx(300,y,str(old));d.line((395,y+14,395+int(125*min(1,t/65)),y+14),width=3,fill='#dfb384');tx(590,y,str(new));tx(730,y,'More false alarms',sf)
  if t==139:im.save(O/'LXC01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
