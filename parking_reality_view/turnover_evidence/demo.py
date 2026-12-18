from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/turnover-evidence'
def main():
 d=json.loads((O/'summary.json').read_bytes());m=d['total'];c=d['ctx'];font=next(Path(a) for a in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(a).exists());fs={i:ImageFont.truetype(str(font),i) for i in (16,19,22,30)};pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'TNE01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#102632');dr=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,col='#eef5ec'):dr.text((x,y),s,font=fs[n],fill=col)
    tx(30,23,'TNE01  |  A stable count can hide turnover',30);tx(32,86,f'Visible label appearances + disappearances: {c["truth_gross"]:,}. Sum of absolute net changes: {c["truth_abs_net"]:,}.',22,'#a3dbbf');tx(32,157,'Method');tx(444,157,'Exact both counts');tx(699,157,'Event location F1')
    for j,(k,n) in enumerate([('D','Signed count only'),('G','Geometric match'),('V','Strong colour conflict veto'),('R','Same-number random veto')]):
        q=m[k];y=209+j*47;tx(32,y,n);tx(455,y,f'{q["exact"]} / {c["n"]}');tx(706,y,'Not supplied' if k=='D' else f'{100*d["f1"][k]:.2f}%')
    tx(32,438,'Targets: changes in visible annotation IDs inside a common observed region.',16,'#e9c1a4');tx(32,475,'Not verified physical identity or facility entry/exit. No original photos shown.',16,'#bfd2d4');dr.rectangle((30,520,30+int(900*(i+1)/200),524),fill='#80caaa');
    if i==115:im.save(O/'TNE01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert not pr.wait()
if __name__=='__main__':main()

