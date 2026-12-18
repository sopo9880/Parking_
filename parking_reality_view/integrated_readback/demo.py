"""Illustrated pipeline + aggregate device measurements only. No input images."""
import json,subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from stats import OUT
def ft(n):
    for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def main():
    v=json.loads((OUT/'summary.json').read_bytes());pr=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','830x450','-r','20','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','22','-movflags','+faststart',str(OUT/'IRB01.mp4')],stdin=subprocess.PIPE);F,S,T=ft(25),ft(17),ft(15)
    ms=v['all_medians'];col={'S':'#b6b9c5','R':'#60c6c1','G':'#f2bd65'}
    for i in range(240):
        im=Image.new('RGB',(830,450),'#101c29');d=ImageDraw.Draw(im)
        d.text((25,15),'IRB01   |   From three buffered pictures to results',font=F,fill='white')
        d.text((25,62),'Every route decodes, detects, segments and serializes. Only the mask readback changes.',font=S,fill='#d4dee3')
        for j,(title,sub) in enumerate((('INPUT','3 JPEG/PNG buffers'),('MODEL','same FP16 forward'),('READBACK','S / R / G'),('OUTPUT','lossless JSON'))):
            x=25+j*201;d.rounded_rectangle((x,111,x+177,186),radius=9,fill='#213649',outline='#927c58' if j==2 else '#3e586b');d.text((x+10,119),title,font=S,fill='white');d.text((x+10,151),sub,font=T,fill='#cbd9dd')
        x=36+(i%100)/99*753;d.ellipse((x-4,194,x+4,202),fill='#efb457')
        d.text((26,219),'Measured median for the entire three-picture bundle (ms; smaller is better)',font=S,fill='white')
        for j,(k,name) in enumerate((('S','Stock full masks'),('R','ROI copies'),('G','4-mask groups + ROI'))):
            y=267+39*j;d.text((28,y),name,font=S,fill='#dce5e7');w=(510*ms[k]/max(ms.values()))*min(1,(i+5)/42);d.rectangle((211,y+3,211+w,y+21),fill=col[k]);d.text((738,y),f'{ms[k]:.1f}',font=S,fill='white')
        d.text((26,407),'Synthetic pipeline diagram. Public photos measured locally; no live feed, network or Jetson.',font=T,fill='#aebec9')
        pr.stdin.write(im.tobytes())
        if i==100:im.save(OUT/'IRB01.png')
    pr.stdin.close();assert pr.wait()==0
if __name__=='__main__':main()
