import json,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from stats import OUT
def ft(n):
    for p in ['C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(p).is_file():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    m=json.loads((OUT/'summary.json').read_bytes())['methods'];f14,f18,f24,f32=[ft(n) for n in (14,18,24,32)]
    enc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'AOC01.mp4')],stdin=subprocess.PIPE)
    for n in range(200):
        img=Image.new('RGB',(960,540),'#10202c');d=ImageDraw.Draw(img);d.text((35,26),'AOC01   |   Is the suggested space really empty?',font=f32,fill='white')
        d.text((36,90),'Invented example, not surveillance footage',font=f18,fill='#a4d9d2')
        for r in range(2):
            for c in range(4):
                x=42+99*c;y=160+107*r;d.rectangle((x,y,x+76,y+79),outline='#c5c1ad',width=2)
                if (r+c+n//75)%3:d.rounded_rectangle((x+11,y+10,x+59,y+65),radius=8,fill='#538a9a')
        d.ellipse((110,216,132,238),outline='#ffaa82',width=3);d.text((39,386),'A false location does not become an empty bay.',font=f14,fill='#ffbe91')
        d.text((509,90),'Actual test / location and state must match',font=f18,fill='#a4d9d2')
        for j,k in enumerate(('B','H','M','F','A')):
            y=145+j*50;v=m[k]['macro'];d.text((515,y),k,font=f24,fill='#dbeced');d.rectangle((555,y+7,797,y+25),fill='#263d4c');d.rectangle((555,y+7,555+int(242*v*min(1,(n+1)/45)),y+25),fill='#72ccbb')
            d.text((815,y),f'{100*v:.1f}%',font=f18,fill='white')
        d.text((510,410),'Camera-balanced mean of empty and occupied F1',font=f14,fill='#c1d0da')
        d.text((36,460),'B all occupied   H detector   M image classifier   F equal mix   A agree or abstain',font=f18,fill='white')
        if n==117:img.save(OUT/'AOC01.png')
        enc.stdin.write(img.tobytes())
    enc.stdin.close();assert enc.wait()==0
if __name__=='__main__':main()

