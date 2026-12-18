from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json,subprocess
OUT=Path(__file__).resolve().parents[1]/'reports/empty-bay-axis'
def main():
 s=json.loads((OUT/'summary.json').read_bytes())['methods'];d0=json.loads((OUT/'measurements.json').read_bytes())['sites'];base=next(Path(q) for q in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(q).exists());fs={n:ImageFont.truetype(str(base),n) for n in (16,19,25,32)}
 enc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'EBA01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#122e33');d=ImageDraw.Draw(im)
    def text(x,y,msg,n=19,c='#f1f5ed'):d.text((x,y),msg,font=fs[n],fill=c)
    text(38,22,'EBA01    |    A direction is not proof of an empty bay',32);text(39,83,'Past vehicle observations to inferred map points / six public camera views',19,'#a9d9cc')
    if i<100:
        text(38,145,'Location + vacancy + direction all had to be correct',25)
        for j,(k,name) in enumerate([('D','Global'),('N','Nearest car'),('H','Local field'),('T','Two dates, coherent'),('Q','Equal budget')]):
            y=216+41*j;text(40,y-6,name);v=s[k];d.rectangle((285,y,285+int(340*v['precision']*min(1,(i+1)/20)),y+13),fill='#b0d8ae');text(650,y-7,f"{100*v['precision']:.1f}%   |   {v['ok']} correct")
        text(38,464,'Bars: precision averaged equally across cameras. Counts: pooled, not averaged.',16)
    else:
        text(38,146,'Same evidence gate, very different camera outcomes',25)
        for j,(k,name) in enumerate([('cam3','CNR 3'),('cam5','CNR 5'),('cam7','CNR 7'),('cam9','CNR 9'),('ufpr04','UFPR04'),('pucpr','PUCPR')]):
            y=211+32*j;v=d0[k]['methods']['T'];text(41,y-7,name);x=int(280*v['ok']/max(1,v['reported']));d.rectangle((220,y,220+x,y+11),fill='#f3c289');text(571,y-7,f"{v['ok']} / {v['reported']} displayed")
        text(38,455,'UFPR04: 447 of 457 marks had no matched annotated bay.',19)
    text(38,506,'Anonymous aggregates; no released pictures, parking positions or private observations.',16,'#a9d9cc')
    if i==160:im.save(OUT/'EBA01.png')
    enc.stdin.write(im.tobytes())
 enc.stdin.close();assert not enc.wait()
if __name__=='__main__':main()
