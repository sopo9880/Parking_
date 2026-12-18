from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/independent-crop'
def main():
 f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());h,b,sm=[ImageFont.truetype(str(f),n) for n in (32,22,18)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'ICR01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#112e39');d=ImageDraw.Draw(im);tx=lambda x,y,v,font=b:d.text((x,y),v,font=font,fill='#f9efd9');tx(35,22,'ICR01   |   An independent second look',h);tx(35,82,'Train in one lot. Read automatic regions in two other lots without supplying a bay map.')
  for i,(name,pos,fp) in enumerate([('PUCPR',89.3,34.4),('UFPR04',61.4,3.6)]):
   x=40+485*i;d.rounded_rectangle((x,151,x+433,396),10,fill='#29464e');tx(x+20,169,name,h)
   for j,(v,label,col) in enumerate([(pos,'Occupied regions alerted','#a0c9ab'),(fp,'Vacant regions alerted','#e6ad80')]):
    y=237+j*78;tx(x+18,y,label,sm);d.rectangle((x+19,y+34,x+19+int(v*3.1*min(t/70,1)),y+48),fill=col);tx(x+332,y+22,f'{v:.1f}%',sm)
  tx(40,433,'On fresh photos, the two sites had different kinds of failure.');tx(40,480,'Unmatched regions have no bay-level truth. An alert does not automatically mean occupied.',sm)
  if t==139:im.save(O/'ICR01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
