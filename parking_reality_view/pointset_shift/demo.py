from ps_io import OUT,read
from shift_math import *
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import subprocess
def main():
 data=read(OUT/'summary.json')['by']['J'];font=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());f={n:ImageFont.truetype(str(font),n) for n in [16,19,22,30]};rng=np.random.default_rng(123);base=rng.uniform([0,0],[300,246],(26,2));u=np.array([24.,-14.])
 cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'PSC01.mp4')];proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
 for j in range(200):
    im=Image.new('RGB',(960,540),'#14293c');d=ImageDraw.Draw(im)
    def txt(p,t,n=19,c='#f2f4ec'):d.text(p,t,font=f[n],fill=c)
    txt((35,23),'PSC01    |    How far did the shared coordinate grid move?',30);txt((36,72),'Only anonymous dots enter the estimator. It never receives IDs, RGB or parking bays.');a=base+[63,169];b=a+u*(.25+.75*min(1,(j%100)/65))
    for xy,other in zip(a,b):
        d.line((tuple(xy),tuple(other)),fill='#73939a',width=1);x,y=xy;d.ellipse((x-4,y-4,x+4,y+4),outline='#ffbf64',width=2);x,y=other;d.ellipse((x-3,y-3,x+3,y+3),fill='#74d7c0')
    txt((42,118),'Two synthetic observations',22);txt((459,120),'Known shift recovered within one pixel',22);txt((459,161),'Public trajectories + simulated shift',16,'#a4c2bd')
    for k,label,y in [('Z','Assume no shift',227),('M','Nearest pairs',277),('V','Displacement vote',327),('G','Vote + supported geometry',377)]:txt((459,y),label);txt((815,y),f"{100*data[k]['ok']:.1f}%")
    txt((39,457),'The same dots could also be cars moving together. Without a fixed anchor, cause is unknown.',19);txt((39,501),'Synthetic diagram, not footage. Unanswered cases count as misses.',16,'#a4c2bd')
    if j==130:im.save(OUT/'PSC01.png')
    proc.stdin.write(im.tobytes())
 proc.stdin.close();assert not proc.wait()
if __name__=='__main__':main()

