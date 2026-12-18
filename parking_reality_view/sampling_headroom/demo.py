from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/sampling-headroom'
def main():
 f=next(p for p in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if p.exists());H,B=[ImageFont.truetype(str(f),n) for n in (33,20)];out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'SHO01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
  m=Image.new('RGB',(1000,556),'#142431');d=ImageDraw.Draw(m);txt=lambda x,y,v,font=B,cl='#eff3ec':d.text((x,y),v,font=font,fill=cl)
  txt(32,28,'SHO01  |  Where do missed sightings go?',H);txt(33,92,'One read per eight seconds. Four overlapping public camera triples.')
  levels=[('15 Hz, all three cameras',1212,'#adc9d4'),('8 s grid, all three cameras',1173,'#84bdb0'),('8 s grid, optimal single read',848,'#e9be75'),('8 s grid, round robin',684,'#da8d79')]
  for j,(s,n,col) in enumerate(levels):
   y=167+76*j;txt(32,y,s);w=int(435*n/1212*min(1,(i+8)/65));d.rectangle((430,y+3,430+w,y+26),fill=col);txt(893,y,str(n))
  txt(32,493,'Future labels were used only to calculate the upper limit. This is not a live policy.')
  if i==147:m.save(O/'SHO01.png')
  out.stdin.write(m.tobytes())
 out.stdin.close();assert out.wait()==0
if __name__=='__main__':main()
