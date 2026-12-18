"""Synthetic cars and coarse density only; right side shows measured public aggregate MAE."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,subprocess,math
from result_math import OUT
def ft(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    s=json.loads((OUT/'summary.json').read_bytes())['groups'];pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','870x490','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'DHM01.mp4')],stdin=subprocess.PIPE)
    title,body,small=ft(25),ft(18),ft(15)
    for i in range(260):
        im=Image.new('RGB',(870,490),'#112333');d=ImageDraw.Draw(im)
        d.text((24,18),'DHM01   |   If the detector misses cars, can density help?',font=title,fill='white')
        d.text((26,74),'Invented scene: boxes vs. expected cell counts',font=body,fill='#b9e1dd')
        for j in range(12):
            x=30+j%4*82;y=143+j//4*65;n=(j*7+3)%4
            d.rectangle((x,y,x+80,y+63),fill=('#263e4a','#335252','#4c6e69','#718777')[n],outline='#8faeae')
            for k in range(n):
                cx=x+10+k*15;cy=y+13+(j+k)%3*5;d.rounded_rectangle((cx,cy,cx+10,cy+20),radius=3,fill='#bad1be')
            if i%130<65 and n:
                d.rectangle((x+9,y+11+(j%3)*5,x+21,y+36+(j%3)*5),outline='#efb86d',width=2)
            else:d.text((x+42,y+41),str(n),font=small,fill='white')
        d.text((398,110),'Real held-out photos: error per grid cell',font=body,fill='white')
        for j,g in enumerate(('pucpr','cnr','ufpr04')):
            y=169+j*70;d.text((400,y),g.upper(),font=small,fill='#cddaeb')
            for t,(k,col) in enumerate((('H','#eac78c'),('M','#6bc5b1'))):
                lab=s[g][k]['cell'];x=475;w=300*lab;yy=y+t*24;d.rectangle((x,yy,x+w,yy+13),fill=col);d.text((x+w+6,yy-3),f'{k}: {lab:.3f}',font=small,fill='white')
        d.text((25,385),'H = detector boxes. M = appearance-based count, not a vehicle location or identity.',font=body,fill='#e5dbc0')
        d.text((25,434),'Density improves the crowded PUCPR sample but worsens spatial error on the other cameras.',font=small,fill='#cbd9db')
        pr.stdin.write(im.tobytes())
        if i==102:im.save(OUT/'DHM01.png')
    pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()
