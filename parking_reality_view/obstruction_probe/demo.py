from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/obstruction-probe'
def main():
 f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());h,b,sm=[ImageFont.truetype(str(f),n) for n in (32,22,18)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'VOP01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#172f3a');d=ImageDraw.Draw(im);tx=lambda x,y,v,font=b:d.text((x,y),v,font=font,fill='#faf1dc')
  tx(32,22,'VOP01   |   What can contradict a vacancy?',h);tx(32,80,'Synthetic grid on an automatic region. Outline means visible body, not ground contact.')
  d.rounded_rectangle((50,147,455,408),12,fill='#46616b');x0=72+int(45*min(1,t/75));d.rounded_rectangle((x0,173,x0+208,370),16,fill='#bf845d')
  for j in range(5):
   for i in range(5):
    x,y=145+i*46,189+j*40;r=6 if i==2 and j==2 else 4;d.ellipse((x-r,y-r,x+r,y+r),fill='#fff0ce')
  tx(502,160,'PUCPR  |  4,836 candidate calls');tx(502,215,'587 reference obstructions');tx(502,254,'1 flagged by the original detector');tx(502,308,'668 outside annotated bounds');tx(502,372,'UFPR04  |  1 of 2,513 unmatched');tx(502,409,'locations had a projected body.',sm)
  tx(32,490,'No silhouette at the sampled pixels does not establish a legal, vacant bay.',sm)
  if t==140:im.save(O/'VOP01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
