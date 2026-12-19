"""Entirely synthetic, offline. Markers and trajectories come from this module, never private logs."""
from engine import Panel
import cv2 as cv,numpy as np,subprocess,shutil
from pathlib import Path
O=Path(__file__).resolve().parents[1]/'reports/integrated-observer'
def main():
    wd,ht=960,540;fps=15;f=shutil.which('ffmpeg');enc=subprocess.Popen([f,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-framerate',str(fps),'-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(O/'IEO01.mp4')],stdin=subprocess.PIPE)
    e=Panel()
    for i in range(180):
        im=np.full((ht,wd,3),(32,26,19),np.uint8);txt=lambda s,p,sz=.6,color=(230,235,231):cv.putText(im,s,p,cv.FONT_HERSHEY_SIMPLEX,sz,color,1,cv.LINE_AA)
        txt('INTEGRATED PARKING OBSERVER', (40,53),1.12);txt('Synthetic interface replay | not a recording or site map',(42,83),.64,(164,190,175))
        src=np.full((300,550,3),(49,46,37),np.uint8);xx=40+int(i*2.1);obs=[[xx,105,xx+28,130,.98,2]]
        if i<52 or i>=70:obs.append([265,184,306,211,.91,2])
        if 114<=i<=129:obs=None
        packet=e.step(i*.5,obs,(300,550))
        for y in range(13):cv.line(src,(0,int(300*y/12)),(550,int(300*y/12)),(61,60,47),1)
        for x in range(17):cv.line(src,(int(550*x/16),0),(int(550*x/16),300),(61,60,47),1)
        for x,y in e.route:cv.circle(src,(int((x+.5)*550/16),int((y+.5)*300/12)),7,(157,137,54),-1)
        for (x,y),ids in e.stop.items():
            if len(ids)>1:cv.circle(src,(int((x+.5)*550/16),int((y+.5)*300/12)),12,(51,126,184),2)
        for z in obs or []:cv.rectangle(src,(z[0],z[1]),(z[2],z[3]),(168,218,97),2)
        im[120:420,40:590]=src;txt('LOCAL TRACK + IMAGE GRID',(615,144),.65);txt(packet['state'].upper(),(615,194),.9,(161,228,136) if obs else (96,157,244))
        txt('Observed boxes: '+str(packet['detections'] if obs else 'unknown'),(615,239));txt('Route cells: '+str(len(e.route)),(615,277));txt('Repeat stop candidates: '+str(sum(len(v)>1 for v in e.stop.values())),(615,315),.52)
        txt('Facility total: disabled',(615,369),.6);txt('Cross-view identity: disabled',(615,397),.51)
        txt('1. Observe     2. Link evidence     3. Hold on input loss     4. Resume',(42,462),.7);txt('A repeated stop is a candidate, not a registered parking space.',(42,502),.6,(164,190,175))
        if i==95:cv.imwrite(str(O/'IEO01.png'),im)
        enc.stdin.write(im.tobytes())
    enc.stdin.close();assert enc.wait()==0
    v=cv.VideoCapture(str(O/'IEO01.mp4'));frames=0;checks=[]
    while True:
        ok,im=v.read()
        if not ok:break
        if frames in (20,95,121,165):checks.append(im.copy())
        frames+=1
    v.release();assert frames==180 and all(float(np.abs(a.astype(float)-b).sum())>10000 for a,b in zip(checks,checks[1:]));print('synthetic demo 180 frames verified')
if __name__=='__main__':main()

