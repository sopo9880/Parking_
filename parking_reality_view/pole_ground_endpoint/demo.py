from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/pole-ground-endpoint'
def main():
 font=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());hf,bf,sf=[ImageFont.truetype(str(font),n) for n in (32,22,18)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'PGE01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#18303a');d=ImageDraw.Draw(im);tx=lambda x,y,v,f=bf:d.text((x,y),v,font=f,fill='#f9f4df');tx(32,22,"PGE01   |   Where does the pole appear to meet the road?",hf)
  tx(32,82,'A 2D proximity test: does ground appear immediately below the visible pole endpoint?')
  d.rectangle((65,147,437,324),fill='#536971');d.rectangle((65,273,437,324),fill='#879e93');d.rectangle((240,157,250,275),fill='#ddbd91');d.rectangle((229,277,261,302),outline='#f7ebcc',width=3)
  for j in range(6):
   for i in range(7):
    if i+7*j<=int(42*min(1,t/65)):d.point((233+i*4,281+j*3),fill='#dce8d4')
  tx(491,165,'Separate drive: 294 reference tips');tx(491,220,'Ground-selected: 132 hits');tx(491,265,'Equal count, lower first: 128 hits')
  tx(35,397,'Ground selection keeps most existing hits but still misses more than half of reference tips.')
  tx(35,470,'A footprint in 3D or physical clearance is not established by pixel adjacency.',sf)
  if t==139:im.save(O/'PGE01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
