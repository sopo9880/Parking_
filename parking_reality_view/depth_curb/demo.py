from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/depth-curb'
def main():
 f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());h,b=[ImageFont.truetype(str(f),n) for n in (32,22)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'DPC01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#172e3c');d=ImageDraw.Draw(im);tx=lambda x,y,v,font=b:d.text((x,y),v,font=font,fill='#f3efe9')
  tx(34,24,'DPC01  |  A sidewalk can lie near the road plane',h);tx(34,85,'Only ambiguous road / sidewalk pixels are evaluated. Both methods may abstain.')
  d.polygon([(54,261),(352,171),(607,171),(693,261)],fill='#718886');d.polygon([(701,261),(614,170),(639,164),(824,259)],fill='#d39c75');tx(91,282,'Road');tx(673,282,'Sidewalk')
  tx(34,344,'Same raw answer count: 102,403 each.')
  for j,(name,acc,err) in enumerate([('Semantic confidence','63.30%',3359),('Depth + semantic agreement','89.36%',9030)]):
   y=397+j*61;tx(34,y,name);tx(370,y,acc);d.rectangle((497,y+5,498+int(err*.025*min(1,t/65)),y+24),fill='#dc9673');tx(759,y,str(err)+' curb errors')
  if t==140:im.save(O/'DPC01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
