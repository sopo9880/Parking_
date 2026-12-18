from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/sighting-budget'
def main():
 font=next(p for p in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if p.exists());H,B=[ImageFont.truetype(str(font),n) for n in (32,21)]
 s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'SGB01.mp4')],stdin=subprocess.PIPE)
 for j in range(200):
  im=Image.new('RGB',(1000,556),'#142530');d=ImageDraw.Draw(im);txt=lambda x,y,q,f=B,col='#eff4f0':d.text((x,y),q,font=f,fill=col)
  txt(36,25,'SGB01  |  Spend one camera read per second',H);txt(36,92,'Illustration: which camera gets the next read? Released metrics below.')
  for row,(label,seq) in enumerate([('Round robin',[1,2,3]*4),('Biased allocation',[1,2,3,3,3,1,2,3,3,3,1,2])]):
   y=182+80*row;txt(36,y,label)
   for ii,c in enumerate(seq):
    x=241+54*ii;cl=['#7bc9b6','#e3ba7f','#8faed4'][c-1];d.rounded_rectangle((x,y-3,x+43,y+41),6,fill=cl if ii<=j//9 else '#324650');txt(x+15,y+3,str(c),B,'#152a35' if ii<=j//9 else '#cbd4cf')
  txt(36,370,'Actually seen at least once (4 overlapping camera triples)')
  txt(36,420,'Round robin: 1,207 / 1,212',H,'#7bc9b6');txt(36,474,'Novelty prediction: 1,197 / 1,212',H,'#e3ba7f')
  if j==161:im.save(O/'SGB01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
