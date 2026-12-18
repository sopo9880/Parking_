from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/background-counterfactual'
def main():
 f=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());h,b=[ImageFont.truetype(str(f),n) for n in (32,21)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'BGC01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#152731');d=ImageDraw.Draw(im);tx=lambda x,y,v,font=b,col='#edf3ee':d.text((x,y),v,font=font,fill=col)
  tx(29,26,'BGC01  |  A median image is not an empty parking lot',h)
  tx(31,99,'A repeated vehicle-shaped pattern can remain in a synthetic background.')
  for j,title in enumerate(['Photo 1','Photo 2','Photo 3','Median']):
   x=35+j*233;tx(x+16,169,title);d.rectangle((x,215,x+166,278),outline='#97b6ba',width=2)
   if t>8 or j<3:d.rounded_rectangle((x+39,224,x+131,267),12,fill='#91bdab' if j<3 else '#e5af73')
  tx(33,344,'Confirmed car-box hits retained')
  for j,(name,n) in enumerate([('Unfiltered',1367),('Median veto',67),('Censored median + coverage guard',1271)]):
   y=393+j*45;tx(32,y,name);d.rectangle((439,y+7,439+int(n*.27*min(1,t/67)),y+26),fill='#8bcab2' if j!=1 else '#eca977');tx(851,y,str(n))
  if t==140:im.save(O/'BGC01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
