from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw,ImageFont
P=Path(__file__).resolve().parent;O=P.parent/'reports/midframe-witness'
def main():
 q=json.loads((O/'summary.json').read_bytes());f=next(Path(n) for n in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(n).exists());fonts={s:ImageFont.truetype(str(f),s) for s in (17,19,24,31)}
 pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'IMW01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#10232c');d=ImageDraw.Draw(im)
    def tx(x,y,s,n=19,c='#e7f4ed'):d.text((x,y),s,font=fonts[n],fill=c)
    tx(32,24,'What can one extra snapshot recover?',31);tx(34,78,'Five visits to the same view. Synthetic example: a car appears, then disappears.',19,'#b4d2ce')
    pos=min(4,i//29)
    for j,s in enumerate(['Start','Early','Middle','Late','End']):
        x=36+182*j;d.rounded_rectangle((x,140,x+155,223),10,outline='#84dcc9' if j==pos else '#526977',width=4 if j==pos else 2)
        if j==1:d.rounded_rectangle((x+38,165,x+116,195),7,fill='#e8b36a')
        tx(x+7,230,s,17)
    tx(35,290,'Measured on 206 public five-frame windows. Event recovery with perfect labels:',19)
    for j,(k,name) in enumerate([('E','Endpoints'),('M','Middle'),('X','Image chosen'),('O','Oracle')]):
        x=36+225*j;tx(x,347,name,19);tx(x,379,f"{100*q['recall'][k]:.1f}%",24,'#8de1be');d.rectangle((x,430,x+int(175*q['recall'][k]),439),fill='#69b9a3')
    tx(35,482,'Label membership changes, not facility arrivals or detected vehicle identities.',17,'#f1c7a4')
    if i==64:im.save(O/'IMW01.png')
    pr.stdin.write(im.tobytes())
 pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()

