"""20-s original geometric demo; never opens actual images or local CCTV."""
import subprocess,shutil
import cv2,numpy as np
from pathlib import Path
from codec import pack,unpack,choose,quality
D=Path(__file__).resolve().parents[1]/'reports'/'boundary-sketch'
def shape(step):
    m=np.zeros((90,144),'u1');cv2.fillPoly(m,[np.array([[4,50],[15,30],[32,24],[54,8],[93,10],[109,27],[130,31],[140,54],[135,70],[90,80],[59,81],[15,71]])],1)
    cv2.ellipse(m,(37,73),(12,8),0,0,360,1,-1)
    if step>=1:cv2.rectangle(m,(65,30),(94,46),0,-1)
    if step>=2:cv2.rectangle(m,(33,0),(37,89),0,-1)
    return m
def run():
    ff=shutil.which('ffmpeg');assert ff
    p=subprocess.Popen([ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','20','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','21','-movflags','+faststart',str(D/'BS01.mp4')],stdin=subprocess.PIPE)
    for i in range(400):
        frame=np.full((540,960,3),(40,30,24),'u1')
        def line(s,x,y,scale=.7,color=(242,239,225)):cv2.putText(frame,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
        line('BS01  |  What survives a 62-byte silhouette?',28,48,.96);step=min(2,i//134);m=shape(step)
        # Slight rotation changes the best wire geometry.
        mat=cv2.getRotationMatrix2D((72,45),10*np.sin(i/42),.88)
        m=cv2.warpAffine(m,mat,(144,90),flags=cv2.INTER_NEAREST)
        tag,pkt,_=choose(m);grid=unpack(pack(m,'G'))[2];adapt=unpack(pkt)[2]
        for j,(name,mm) in enumerate([('Input silhouette',m),('Fixed 20x20 grid',grid),('Adaptive: '+tag,adapt)]):
            col=27+j*311;line(name,col,150,.64)
            rgb=np.full((90,144,3),(57,53,46),'u1');rgb[mm!=0]=(185,190,91);rgb[(m!=0)&(mm==0)]=(65,88,216);rgb[(m==0)&(mm!=0)]=(178,83,210)
            frame[173:353,col:col+288]=cv2.resize(rgb,(288,180),interpolation=cv2.INTER_NEAREST)
            line('mask IoU: %.1f%%'%(100*quality(m,mm)),col,385,.62)
        line(['Solid object','Interior gap: one span can fill holes','Split contour: one span can bridge gaps'][step],28,436,.68)
        line('Original synthetic shape | red: lost pixels | purple: added pixels',28,491,.62)
        if i==190:cv2.imwrite(str(D/'BS01.png'),frame)
        p.stdin.write(frame.tobytes())
    p.stdin.close();assert p.wait()==0
if __name__=='__main__':run()
