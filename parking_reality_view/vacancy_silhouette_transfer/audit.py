from shared import *
from scipy.optimize import linear_sum_assignment
from collections import Counter
def hit_anchor(a,B,boxes):
    q=np.zeros((len(B),len(boxes)))
    for i,(l,t,r,b) in enumerate(B):
        for j,(x,y,X,Y) in enumerate(boxes):
            w=max(0,min(r,X)-max(l,x));h=max(0,min(b,Y)-max(t,y));s=w*h
            u=(r-l)*(b-t)+(X-x)*(Y-y)-s
            if u>0 and s/u>=.5:q[i,j]=min(q.shape)+1+s/u
    ii,jj=linear_sum_assignment(q,maximize=True);return any(i==a and q[i,j]>0 for i,j in zip(ii,jj))
def full(a):
    layer=np.zeros((720,1280),np.uint8)
    for pts in a['segmentation']:
        q=np.array(pts).reshape(-1,2).round().astype(np.int32)
        if len(q)>2:cv2.drawContours(layer,[q],-1,1,cv2.FILLED)
    return layer.astype(bool)
def main():
    meas=json.loads((C/'raw.json').read_bytes());plan=json.loads((C/'plan.json').read_bytes());res=json.loads((O/'results.json').read_bytes())
    assert meas['seal']==res['sealed_cases']==sha((C/'plan.json').read_bytes());assert res['sealed_measurements']==sha((C/'raw.json').read_bytes())
    images=0;pix=0;outs={};area=0
    for g,rows in plan.items():
        z,ix,ims,ref,sp=by_site(g);B=np.asarray(z['anchors'])*[1280,720,1280,720];by={};stat={s:Counter() for s in 'RCP'};pairs=Counter()
        for (j,a,oc,ci,em,n),zz in zip(rows,meas['sites'][g],strict=True):
            dates=[tuple(ix[k]['date']) for k in (j,oc,em)];assert dates[0]>max(dates[1:]) and len(set(dates))==3 and j not in by and a not in by.values();by[j]=a
            R0,D,N=[raw(ims[k],ix[k]) for k in (j,oc,em)];anns=[ref[str(ix[k]['key'])][1] for k in (j,oc,em)];m=full(anns[1][ci]);assert m.sum()==n;area+=n
            for group in (anns[0],anns[2]):
                # First filter the bounding boxes; the actual overlap uses independently rasterized masks.
                ymin,xmin=np.argwhere(m).min(0);ymax,xmax=np.argwhere(m).max(0);other=np.zeros_like(m)
                for c in group:
                    geo=np.concatenate([np.asarray(q).reshape(-1,2) for q in c['segmentation'] if len(q)>=6])
                    if geo[:,0].max()>=xmin and geo[:,1].max()>=ymin and geo[:,0].min()<=xmax and geo[:,1].min()<=ymax:other|=full(c)
                assert (other&m).sum()*100<=n
            c0={}
            for s,src in [('R',R0),('C',D),('P',N)]:
                v=zz[s];frame=np.where(m[:,:,None],src,R0);assert sha(frame.tobytes())==v['sha'] and not np.any(frame[~m]!=R0[~m]) and int(np.any(frame!=R0,axis=2).sum())==v['changed']
                h=hit_anchor(a,B,v['bb']);w=4*v['dist'][0]<3*v['dist'][1];ok=not h and w
                assert (h,w,ok)==(v['H'],v['V'],v['vacant']);c0[s]=(ok,w)
                stat[s].update(dict(n=1,detected=int(h),appearance_clear=int(w),final_clear=int(ok)));pix+=frame.shape[0]*frame.shape[1];images+=1
            for index,metric in enumerate(['final','appearance']):
                car=c0['C'][index];sham=c0['P'][index];pairs['car_only_'+metric+'_rejection']+=int(sham and not car);pairs['sham_only_'+metric+'_rejection']+=int(car and not sham)
        gt=res['sites'][g];assert all(dict(c)==gt['arms'][s] for s,c in stat.items()) and all(gt[k]==v for k,v in pairs.items())
        outs[g]=dict(cases=len(rows),raw_ok=int(stat['R']['final_clear']),car_rejected=len(rows)-int(stat['C']['final_clear']),sham_rejected=len(rows)-int(stat['P']['final_clear']))
    out=dict(mismatches=0,sites=outs,pixel_positions=pix,frames=images,transplant_area=area);dump(O/'audit.json',out);print(out)
if __name__=='__main__':main()

