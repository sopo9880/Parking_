from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/arrival-echo-ledger'
def main():
 f=next(p for p in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if p.exists());h,b=[ImageFont.truetype(str(f),n) for n in (32,22)]
 out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'ECL01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#122431');d=ImageDraw.Draw(im);txt=lambda xy,s,font=b,col='#f0f3ee':d.text(xy,s,font=font,fill=col)
  txt((33,26),'ECL01  |  Trace an alert back to its original witness',h)
  txt((35,104),'Camera A: native alert');txt((35,206),'Camera B: peer-assisted alert')
  for y in [122,225]:d.ellipse((401,y-10,423,y+12),fill='#75cbb0')
  if t>=32:
   d.line((426,122,594,173,426,225),fill='#efb166',width=4);txt((611,155),'One evidence cluster',b,'#efb166')
  txt((36,297),'55 joined clusters in real public camera observations')
  lines=[('Same new occupancy',22,'#78d8b7'),('Same location, not an arrival',9,'#edc37b'),('Unverified location or state',24,'#9fabbe')]
  for j,(name,n,color) in enumerate(lines):
   y=354+j*52;txt((36,y),name);w=int(n*10*min(1,max(0,(t-25)/70)));d.rectangle((405,y+6,405+w,y+24),fill=color);txt((695,y),str(n),b,color)
  if t==175:im.save(O/'ECL01.png')
  out.stdin.write(im.tobytes())
 out.stdin.close();assert out.wait()==0
if __name__=='__main__':main()
