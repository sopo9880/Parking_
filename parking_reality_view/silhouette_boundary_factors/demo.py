from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import subprocess,json
O=Path(__file__).resolve().parent.parent/'reports/silhouette-boundary-factors'
def main():
    data=json.loads((O/'results.json').read_bytes())['sites'];f=next(p for p in (Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')) if p.exists());font=ImageFont.truetype(str(f),31);body=ImageFont.truetype(str(f),20)
    run=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','960x540','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'SBF01.mp4')],stdin=subprocess.PIPE)
    for k in range(200):
        im=Image.new('RGB',(960,540),'#182932');d=ImageDraw.Draw(im);d.text((30,20),'SBF01  |  When a softer edge helps and hurts',font=font,fill='white');d.text((31,80),'31 paired composites. Number of times a vacancy was revoked (out of 31).',font=body,fill='#c6dbd7')
        d.text((318,133),'Vehicle inserted: should revoke',font=body,fill='#83d5bc');d.text((640,133),'Empty surface: should keep',font=body,fill='#efa66b')
        labs=['Hard edge','Brightness aligned','Feathered edge','Feathered + aligned']
        for i,m in enumerate(['H0','H1','F0','F1']):
            y=192+65*i;d.text((35,y-3),labs[i],font=body,fill='white')
            for arm,x,col in [('C',333,'#83d5bc'),('P',643,'#efa66b')]:
                v=31-sum(s[arm][m]['clear'] for s in data.values());d.rounded_rectangle((x,y,x+220,y+19),8,fill='#33434b')
                w=int(v/31*220*min(1,(k+1)/70))
                if w>0:d.rectangle((x,y,x+w,y+19),fill=col)
                d.text((x+230,y-5),str(v),font=body,fill='white')
        d.text((30,475),'Aggregate data only. These edits are not real arrivals or a new-site accuracy test.',font=body,fill='#b5c3c1')
        if k==150:im.save(O/'SBF01.png')
        run.stdin.write(im.tobytes())
    run.stdin.close();assert run.wait()==0
if __name__=='__main__':main()

