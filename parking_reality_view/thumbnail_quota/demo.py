from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/thumbnail-quota'
def main():
 f=next(p for p in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if p.exists());hd,bd=[ImageFont.truetype(str(f),s) for s in (32,22)];pro=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'THQ01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#132b35');d=ImageDraw.Draw(im);tx=lambda x,y,s,font=bd,col='#edf4ef':d.text((x,y),s,font=font,fill=col)
  tx(33,24,'THQ01  |  Equal camera quotas, different ordering',hd)
  tx(33,90,'Each camera gets one full read per three scene indices.')
  for j,(title,seq) in enumerate([('Fixed',[0,1,2]),('Preview example',[2,0,1])]):
   y=171+j*79;tx(34,y,title)
   for k,c in enumerate(seq):
    x=340+139*k;d.rounded_rectangle((x,y-8,x+100,y+43),7,fill=['#a1c5d7','#87c9b9','#dfb975'][c]);tx(x+24,y+1,'Cam '+str(c),bd,'#18303a')
  n=min(1,t/60)
  for j,(s,k,color) in enumerate([('Fixed',462,'#a1c5d7'),('Preview',449,'#dfb975'),('Oracle',477,'#87c9b9')]):
   y=350+55*j;tx(34,y,s);d.rectangle((285,y+7,285+int(k*.97*n),y+25),fill=color);tx(775,y,str(k)+' hits')
  if t==159:im.save(O/'THQ01.png')
  pro.stdin.write(im.tobytes())
 pro.stdin.close();assert pro.wait()==0
if __name__=='__main__':main()
