from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import subprocess,json
OUT=Path(__file__).resolve().parents[1]/'reports/open-forecast-coverage'
def main():
 a=json.loads((OUT/'summary.json').read_bytes())['methods'];fp=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).exists());fs={i:ImageFont.truetype(str(fp),i) for i in (15,18,22,32)}
 ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'OFC01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#f5f0e7');d=ImageDraw.Draw(im)
    def txt(x,y,v,n=18,c='#233944'):d.text((x,y),v,font=fs[n],fill=c)
    txt(34,23,'OFC01   |   Count the cars without a usable history',32);txt(37,80,'Success: moving car AND future endpoint within five synthetic image pixels.')
    cond='N' if i<100 else 'S';v=a[cond];txt(38,143,('Basic sensor' if cond=='N' else 'Noisier sensor with additional missing detections')+'  /  same 12 clips',22)
    txt(38,200,'Forecast rule');txt(307,200,'Recall, all movers');txt(610,200,'Precision of reports')
    for r,(k,name) in enumerate([('K','Strict history'),('U','Flexible history'),('J','Irregular quadratic'),('M','Equal blend')]):
        y=263+r*39;z=v[k];txt(38,y-7,name)
        for key,x,col in [('recall',308,'#4c857e'),('precision',611,'#bc774b')]:
            per=z[key];d.rectangle((x,y,x+round(145*per),y+13),fill=col);txt(x+159,y-8,f'{100*per:.1f}%')
    txt(38,452,'Missing detections and inaccurate endpoints both count against recall.',18);txt(38,506,'Label-based simulation, not an independent lot or a real three-camera deployment.',15)
    if i==155:im.save(OUT/'OFC01.png')
    ff.stdin.write(im.tobytes())
 ff.stdin.close();assert not ff.wait()
if __name__=='__main__':main()
