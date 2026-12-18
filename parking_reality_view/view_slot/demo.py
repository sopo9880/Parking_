from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/view-slot'
def main():
 r=json.loads((O/'summary.json').read_bytes())['total'];f=next(Path(v) for v in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(v).exists());fs={n:ImageFont.truetype(str(f),n) for n in (16,20,24,30)};pc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'VSR01.mp4')],stdin=subprocess.PIPE)
 scenes=[('known','Known camera, later dates'),('other_view','Unregistered camera at the same lot'),('mixture','Composite of two registered views'),('replay','Original setup photograph replayed')]
 for ix in range(200):
    tag,title=scenes[ix//50];im=Image.new('RGB',(960,540),'#162633');d=ImageDraw.Draw(im)
    def tx(x,y,s,k=20,c='#eaf1e9'):d.text((x,y),s,font=fs[k],fill=c)
    tx(32,22,'VSR01  |  Which saved view did this feed return to?',30);tx(32,86,title,24,'#b8d9cc');tx(36,156,'Method');tx(503,156,'Correct');tx(646,156,'Wrong slot');tx(800,156,'Abstain')
    for j,(k,l) in enumerate([('F','Force nearest brightness pattern'),('G','Gate brightness pattern'),('H','Gate spatial edge pattern'),('J','Accept only matching votes')]):
        a,b,c=r[tag][k];y=219+52*j;tx(36,y,l);tx(520,y,str(a),20,'#7fe0be');tx(684,y,str(b),20,'#f2ae93');tx(829,y,str(c),20,'#c0cad8')
    tx(33,475,'View similarity is not hardware identity or proof of a live feed. No source frames are shown.',16,'#c1d1d4');
    if ix==80:im.save(O/'VSR01.png')
    pc.stdin.write(im.tobytes())
 pc.stdin.close();assert not pc.wait()
if __name__=='__main__':main()

