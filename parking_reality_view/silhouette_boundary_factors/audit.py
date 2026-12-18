from run import O,C,locked,by_site,bounds,mask,raw,sha,dump,np,cv2
import json,sys
from pathlib import Path
from collections import Counter
from scipy.optimize import linear_sum_assignment
def matched(B,boxes,a):
    b=np.asarray(boxes,float).reshape(-1,4);q=np.zeros((len(B),len(b)))
    for i,(l,t,r,d) in enumerate(B):
        for j,(x,y,X,Y) in enumerate(b):
            both=max(0,min(r,X)-max(l,x))*max(0,min(d,Y)-max(t,y));union=(r-l)*(d-t)+(X-x)*(Y-y)-both
            if union and 2*both>=union:q[i,j]=min(q.shape)+1+both/union
    ii,jj=linear_sum_assignment(-q);return any(i==a and q[i,j]>0 for i,j in zip(ii,jj))
def rebuild(dst,src,roi,k):
    d0=cv2.distanceTransform(np.pad(roi.astype(np.uint8),1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[1:-1,1:-1];d=np.sqrt(np.rint(d0.astype(float)**2));ring=(d<=2)&roi
    if k[-1]=='1':
        off=[]
        for ch in range(3):
            vals=sorted((dst[:,:,ch][ring].astype(int)-src[:,:,ch][ring].astype(int)).tolist());off.append((vals[(len(vals)-1)//2]+vals[len(vals)//2])/2)
    else:off=[0.,0.,0.]
    target=np.clip(src.astype(float)+off,0,255);a=np.zeros(roi.shape,float);w=max(2,.2*min(roi.shape))
    if k[0]=='F':
        t=np.minimum(1,d/w);a=t*t*(3-2*t)
    else:a[roi]=1.
    out=dst.copy()
    for ch in range(3):out[:,:,ch]=np.rint(target[:,:,ch]*a+dst[:,:,ch]*(1-a)).astype(np.uint8)
    diff=np.abs(dst.astype(np.int32)-out.astype(np.int32));return out,int(diff[ring].sum()),int(ring.sum()),int(diff[roi].sum())
def main():
    plan,old=locked();f=C/'records.json';rec=json.loads(f.read_bytes());res=json.loads((O/'results.json').read_bytes());assert res['seal']==sha(f.read_bytes())
    count=refn=agg=0;maxout=0
    for g,rows in plan.items():
        z,ix,ims,car,_=by_site(g);G={};B=np.array(z['anchors'])*[1280,720,1280,720]
        for idx,(j,a,occ,ci,emp,area) in enumerate(rows):
            base=raw(ims[j],ix[j]);ann=car[str(ix[occ]['key'])][1][ci];bb=bounds(ann);l,t,r,b=bb;roi=mask(ann,bb)
            for arm,src in [('C',occ),('P',emp)]:
                D=raw(ims[src],ix[src])[t:b,l:r];hzero=old[g][idx][arm]
                for mode in ('H0','H1','F0','F1'):
                    v=rec[g][idx][arm][mode];y,ed,n,tot=rebuild(base[t:b,l:r],D,roi,mode);frame=base.copy();frame[t:b,l:r]=y
                    assert sha(frame.tobytes())==v['sha'] and ed==v['ring_abs'] and n==v['ring'] and tot==v['all_abs'] and area==v['area']
                    assert not np.any(base[t:b,l:r][~roi]!=y[~roi]);det=matched(B,v['bb'],a);vis=4*v['dist'][0]<3*v['dist'][1];clear=not det and vis;assert (det,vis,clear)==(v['H'],v['V'],v['clear']);count+=1
                    if mode=='H0':assert v['sha']==hzero['sha'];refn+=1
                    G.setdefault((arm,mode),Counter()).update(dict(n=1,detected=int(det),v_clear=int(vis),clear=int(clear),restored=int(not hzero['vacant'] and clear),lost=int(hzero['vacant'] and not clear),area=area,ring=n,ring_abs=ed,all_abs=tot))
        for (arm,k),c in G.items():assert dict(c)==res['sites'][g][arm][k];agg+=len(c)
    value=dict(mismatches=0,reconstructed_images=count,reference_images=refn,measurements=agg,pixel_positions=count*1280*720);dump(O/'audit.json',value);print(value)
if __name__=='__main__':main()

