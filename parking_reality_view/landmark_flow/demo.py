from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/landmark-flow'
def main():
 font=next(x for x in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if x.exists());hf,bf,sf=[ImageFont.truetype(str(font),n) for n in (32,22,18)];s=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','1000x556','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'LFT01.mp4')],stdin=subprocess.PIPE)
 for t in range(200):
  im=Image.new('RGB',(1000,556),'#18303a');d=ImageDraw.Draw(im);tx=lambda x,y,v,f=bf:d.text((x,y),v,font=f,fill='#f9f4df');tx(32,22,"LFT01 | Can nearby image motion restore a missed pole tip?",hf)
  tx(34,80,'Synthetic illustration only: the endpoint is not a verified physical anchor.',sf)
  for j in range(3):
   x=48+310*j;d.rectangle((x,158,x+274,346),outline='#78999d',width=2);d.line((x+12,296,x+262,296),fill='#a9bfc0',width=2);shift=(t%60)*.65;prev=x+90;cur=prev+shift
   d.line((cur,197,cur,287),fill='#a5dad6',width=6);d.ellipse((prev-5,282,prev+5,292),fill='#e99e60');goal=cur if j!=1 else prev;d.ellipse((goal-7,280,goal+7,294),outline='#a4df91',width=2);tx(x+12,310,['F: flow','Z: zero-motion','P: prior only'][j],sf)
  tx(36,382,'Held-out road images:  predicted extras / matched ground-adjacent tips',sf)
  tx(36,421,'F 154 / 32  (test)       F 54 / 12  (validation)')
  tx(36,480,'Inference only. Most proposed additions have no matching annotated endpoint.',sf)
  if t==139:im.save(O/'LFT01.png')
  s.stdin.write(im.tobytes())
 s.stdin.close();assert s.wait()==0
if __name__=='__main__':main()
