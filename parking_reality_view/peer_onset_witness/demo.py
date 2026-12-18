from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/peer-onset-witness'
def main():
 font=next(p for p in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if p.exists());H=ImageFont.truetype(str(font),30);B=ImageFont.truetype(str(font),21)
 cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'PON01.mp4')]
 p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 for t in range(200):
  i=Image.new('RGB',(1000,556),'#122330');d=ImageDraw.Draw(i);txt=lambda xy,s,f=B,col='#edf4f4':d.text(xy,s,font=f,fill=col)
  txt((38,20),'PON01  |  Read the change, not just the presence',H);txt((39,79),'Observed at an automatically mapped position');txt((365,137),'Before');txt((530,137),'After');txt((710,137),'Evidence')
  for row,(label,cells,word) in enumerate([('Target camera',[0,0],'Neither frame'),('Peer case A',[1,1],'Already occupied'),('Peer case B',[0,1],'Newly occupied')]):
   y=205+row*62;txt((40,y),label)
   for k,x in enumerate([379,545]):
    d.rounded_rectangle((x,y-5,x+58,y+31),7,outline='#77a0aa',width=2)
    if cells[k] and (not k or t>=28):d.rounded_rectangle((x+8,y+3,x+50,y+24),7,fill='#f2b76f')
   if t>=54:txt((710,y),word,col='#79dbbc' if row==2 else '#b8c8d1')
  d.line((40,393,956,393),fill='#456373',width=2)
  txt((42,412),'Added alerts:                               True new occupancy          False alerts')
  txt((42,454),'Peer present now                                     39                             340')
  txt((42,489),'Peer newly occupied                                38                               25',col='#79dbbc')
  if t==185:i.save(O/'PON01.png')
  p.stdin.write(i.tobytes())
 p.stdin.close();assert p.wait()==0
if __name__=='__main__':main()
