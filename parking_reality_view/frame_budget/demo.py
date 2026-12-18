"""A deliberately synthetic car-silhouette queue; no user images are used."""
import sys,subprocess,shutil
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'boundary_sketch'))
from codec import choose,unpack,quality
from allocate import solver,LEVEL,COST
D=ROOT/'reports'/'frame-budget'
def scenes():
    rows=[]
    for j in range(6):
        m=np.zeros((61,91),'u1')
        if j==0:m[:]=1
        else:
            cv2.ellipse(m,(45,31),(41,25),(-27+12*j),0,360,1,-1)
            if j>=2:cv2.rectangle(m,(28,19),(34+j,24+j),0,-1)
            if j>=3:cv2.circle(m,(60,32),3+j,0,-1)
            if j>=4:m[16:40,48:50]=0
        rows.append(m)
    return rows
def run():
    ms=scenes();allp=[];q=[]
    for m in ms:
        pp=[];qq=[]
        for k in LEVEL:
            a,p,r=choose(m,k);pp.append(p);qq.append(round(r[a]*1e6))
        q.append(qq);allp.append(pp)
    p=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','960x540','-r','20','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','21','-movflags','+faststart',str(D/'FB01.mp4')],stdin=subprocess.PIPE)
    for i in range(400):
        f=np.full((540,960,3),(43,33,24),'u1')
        def text(s,x,y,k=.65,c=(240,240,230)):cv2.putText(f,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,k,c,1,cv2.LINE_AA)
        cap=264 if i<220 else 211;choices=([1]*6 if i<95 else solver(q,cap))
        title='Uniform 44 bytes per shape' if i<95 else 'Choose sizes within one frame budget'
        text('FB01 | Same objects, different bandwidth',25,43,.94);text(title,27,83)
        for j,(m,b) in enumerate(zip(ms,choices)):
            dec=unpack(allp[j][b],LEVEL[b])[2];rgb=np.full((*m.shape,3),(58,50,40),'u1');rgb[dec!=0]=(95,194,157);rgb[(m!=0)&(dec==0)]=(68,95,223);rgb[(m==0)&(dec!=0)]=(195,83,208)
            x,y=28+306*(j%3),102+168*(j//3);f[y:y+115,x:x+194]=cv2.resize(rgb,(194,115),interpolation=cv2.INTER_NEAREST)
            text('%d B   |   %.1f%% IoU'%(COST[b],100*quality(m,dec)),x,y+140,.6)
        cost=sum(COST[j] for j in choices);text('Used %d / %d bytes'%(cost,cap),26,457,.73);cv2.rectangle(f,(27,477),(27+int(850*cost/cap),488),(88,188,205),-1)
        text('Synthetic illustration; mask fidelity is not accuracy against human labels.',26,520,.58)
        if i==160:cv2.imwrite(str(D/'FB01.png'),f)
        p.stdin.write(f.tobytes())
    p.stdin.close();assert p.wait()==0
if __name__=='__main__':run()
