from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/exposed-pavement'
def main():
 f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());h,b,sm=[ImageFont.truetype(str(f),n) for n in (34,22,18)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'EPR01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#153038');d=ImageDraw.Draw(im);tx=lambda x,y,v,font=b:d.text((x,y),v,font=font,fill='#f5f0df')
  tx(34,22,'EPR01  |  Pavement is not proof of vacancy',h);tx(34,85,'One synthetic automatic region, observed twice. No parking bays supplied.')
  for x,title in [(50,'Past: detector saw a car'),(520,'Now: road or floor exposed')]:
   d.rounded_rectangle((x,138,x+420,279),10,fill='#637778');d.rectangle((x+112,166,x+306,249),outline='#f3c991',width=3)
   if x==50:d.rounded_rectangle((x+130,176,x+287,239),8,fill='#33485d')
   else:d.line((x+118,230,x+118+int(182*min(t/90,1)),181),fill='#adcbaf',width=4)
   tx(x+12,285,title,sm)
  tx(34,349,'At equal answer counts, current pavement found more registered vacancies:')
  for i,(name,a,v) in enumerate([('PUCPR','4,197','3,582'),('UFPR04','511','494')]):
   y=402+i*44;tx(44,y,name);tx(248,y,'Current: '+a);tx(549,y,'History-adjusted: '+v)
  tx(34,510,'UFPR04: 2,513 history-adjusted answers had no matched reference bay.',sm)
  if t==145:im.save(O/'EPR01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
