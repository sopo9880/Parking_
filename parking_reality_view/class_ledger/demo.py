from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/class-ledger'
def main():
 f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());h,b=[ImageFont.truetype(str(f),n) for n in (32,22)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'VCL01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#19303b');d=ImageDraw.Draw(im);tx=lambda x,y,v,font=b:d.text((x,y),v,font=font,fill='#f1f0e9')
  tx(35,24,'VCL01  |  A long silhouette does not identify a bus',h);tx(35,85,'Second half: 726 images, 40 visible bus annotations across six cameras.')
  for j,(v,issued,hits) in enumerate([('Bus labels only',376,39),('Add long truck masks',378,39),('Add every truck',721,39)]):
   y=161+j*83;tx(34,y,v);d.rectangle((330,y,330+int(issued*.50*min(1,t/60)),y+24),fill='#d29f70');tx(700,y,str(issued)+' candidates');tx(700,y+30,str(hits)+' matched')
  tx(34,451,'Truck-labeled boxes matched 191 official car locations, zero bus locations.');tx(34,495,'Counts are image annotations, not distinct vehicles or trips.')
  if t==140:im.save(O/'VCL01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
