import json,math,subprocess
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
OUT=Path(__file__).resolve().parents[1]/'reports/shape-axis'
def main():
 s=json.loads((OUT/'summary.json').read_bytes())['macro'];font=next(Path(p) for p in ('C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') if Path(p).is_file());ft={i:ImageFont.truetype(str(font),i) for i in (15,18,23,33)}
 ff=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x540','-r','20','-i','-','-c:v','libx264','-preset','fast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/'AXG01.mp4')],stdin=subprocess.PIPE)
 for i in range(200):
    im=Image.new('RGB',(960,540),'#fbf6eb');d=ImageDraw.Draw(im)
    def text(x,y,msg,size=18,col='#213c46'):d.text((x,y),msg,font=ft[size],fill=col)
    text(33,21,'AXG01   |   A car outline is not the painted bay',33);text(36,80,'Six held-out public views  /  180-degree symmetric image axes, not real-world headings.')
    def rot(cx,cy,a,x,y):return (cx+math.cos(a)*x-math.sin(a)*y,cy+math.sin(a)*x+math.cos(a)*y)
    def obj(cx,cy,a,w,h,col,fill=None):
        pts=[rot(cx,cy,a,x,y) for x,y in [(-w,-h),(w,-h),(w,h),(-w,h)]];d.polygon(pts,fill=fill);d.line(pts+[pts[0]],fill=col,width=3);d.line((rot(cx,cy,a,-w*1.12,0),rot(cx,cy,a,w*1.12,0)),fill=col,width=4)
    obj(209,270,-.50,139,65,'#b06b44');obj(209,270,-.16+.1*math.sin(i/28),102,35,'#247c80','#cae6df')
    text(50,409,'Drawn geometry, not a camera frame.',15)
    text(435,144,'Within 15 degrees of the target',23)
    for j,(t,k,name) in enumerate([('body','S','Mask to body'),('bay','S','Mask to bay'),('bay','G','Single-car fit to bay'),('bay','L','Local pool to bay')]):
        y=210+49*j;v=s[t][k]['hit15'];text(436,y-6,name,18);d.rectangle((635,y,635+round(v*189*min(1,(i+1)/23)),y+12),fill='#267c7b' if t=='body' else '#b46b43');text(837,y-7,f'{v*100:.1f}%')
    text(36,476,'Scores are conditional on detection and an elongated reference shape.',18);text(36,505,'Hardest transfer: PUCPR matched 839 of 4,108 eligible vehicle/bay references.',15)
    if i==80:im.save(OUT/'AXG01.png')
    ff.stdin.write(im.tobytes())
 ff.stdin.close();assert ff.wait()==0
if __name__=='__main__':main()
