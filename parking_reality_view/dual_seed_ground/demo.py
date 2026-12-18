from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/dual-seed-ground'
def main():
 f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());h,b=[ImageFont.truetype(str(f),n) for n in (32,22)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'DSG01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#18303a');d=ImageDraw.Draw(im);tx=lambda x,y,v,font=b:d.text((x,y),v,font=font,fill='#f1efe8')
  tx(32,24,'DSG01  |  Match answer types, not just answer counts',h);tx(32,82,'New sequence: 101 frames. Is each patch connected to road or sidewalk evidence?')
  for i,(x,v) in enumerate([(90,'Road seed'),(456,'Patch'),(756,'Sidewalk seed')]):
   d.ellipse((x+42,185,x+64,207),fill=['#7cb3a9','#f0e2c0','#d49c77'][i]);tx(x,226,v)
  d.line((154,196,155+int(340*min(1,t/70)),196),fill='#84b6a9',width=4);d.line((510,196,510+int(286*min(1,t/70)),196),fill='#d49c77',width=4)
  tx(32,323,'Accuracy on answered boundary pixels')
  for j,(v,a) in enumerate([('Graph evidence',64.45),('Equal total answers',64.18),('Equal road and sidewalk answers',68.22)]):
   y=371+j*48;tx(34,y,v);d.rectangle((435,y+4,436+int(a*4.2*min(1,t/65)),y+25),fill='#9dbbad');tx(795,y,f'{a:.2f}%')
  if t==140:im.save(O/'DSG01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
