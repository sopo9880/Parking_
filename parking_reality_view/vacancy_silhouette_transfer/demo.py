from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess
O=Path(__file__).resolve().parent.parent/'reports/vacancy-silhouette-transfer'
def main():
    font=next(p for p in [Path('C:/Windows/Fonts/segoeui.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if p.exists());big=ImageFont.truetype(str(font),33);sm=ImageFont.truetype(str(font),21)
    ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s','960x540','-r','20','-pix_fmt','rgb24','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'VST01.mp4')],stdin=subprocess.PIPE)
    for f in range(200):
        im=Image.new('RGB',(960,540),'#11242b');d=ImageDraw.Draw(im);d.text((27,20),'VST01  |  Same silhouette, two different contents',font=big,fill='white');d.text((31,75),'A synthetic illustration of a paired experiment on public photos',font=sm,fill='#afcbc9')
        for i,(name,label) in enumerate([('Original vacancy','31 / 31 clear'),('Vehicle inserted','0 / 31 clear'),('Empty surface inserted','17 / 31 clear')]):
            x=28+311*i;d.rounded_rectangle((x,144,x+286,394),15,fill='#25404a');d.text((x+14,154),name,font=sm,fill='white');d.line((x+53,325,x+86,213,x+222,213,x+192,325),fill='#b2c3bf',width=3)
            outline=[(x+96,300),(x+98,266),(x+112,246),(x+128,230),(x+164,230),(x+175,242),(x+174,271),(x+153,303)]
            if i and f>=40:
                fill='#dab55c' if i==1 else '#788e89';d.polygon(outline,fill=fill)
                if i==1:d.polygon([(x+115,257),(x+135,238),(x+155,239),(x+160,250),(x+147,267)],fill='#384b52')
            if f>=95:d.text((x+15,347),label,font=sm,fill='#e4c886')
        d.text((31,425),'The detector reacted to some car-shaped edits even when the donor surface was empty.',font=sm,fill='#dce8df');d.text((31,470),'No original footage, images, positions or vehicle identities are shown.',font=sm,fill='#9ab3ac')
        if f==150:im.save(O/'VST01.png')
        ff.stdin.write(im.tobytes())
    ff.stdin.close();assert ff.wait()==0
if __name__=='__main__':main()

