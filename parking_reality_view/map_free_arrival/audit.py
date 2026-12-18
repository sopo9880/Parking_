from resources import *
from scipy.optimize import linear_sum_assignment
from math import floor,ceil
def links(A,B):
    q=np.zeros((len(A),len(B)))
    for i,(x,y,X,Y) in enumerate(A):
        for j,(l,t,r,b) in enumerate(B):
            I=max(min(X,r)-max(x,l),0)*max(min(Y,b)-max(y,t),0);U=(X-x)*(Y-y)+(r-l)*(b-t)-I
            if U>0 and 2*I>=U:q[i,j]=min(q.shape)+1+I/U
    I,J=linear_sum_assignment(q,maximize=True);return {int(i):int(j) for i,j in zip(I,J) if q[i,j]>0}
def rect(b,s):
    x,y,X,Y=b;w,h=(X-x)/2,(Y-y)/2;c=x+w;d=y+h
    return max(0,floor(c-s*w)),max(0,floor(d-s*h)),min(1280,ceil(c+s*w)),min(720,ceil(d+s*h))
def vision(df,b):
    x,y,X,Y=rect(b,1.4);l,t,r,d=rect(b,1);i,j,k,m=rect(b,.6)
    bg=np.concatenate([df[y:t,x:X].ravel(),df[d:Y,x:X].ravel(),df[t:d,x:l].ravel(),df[t:d,r:X].ravel()]);fg=df[j:m,i:k].ravel()
    if len(bg)<24 or not len(fg):return False
    center=np.quantile(bg,.5);a=np.quantile(np.abs(fg-center),.5);z=np.quantile(np.abs(bg-center),.5);return a>=8 and 2*a>=3*z
def tag_ann(l0,l1,ca):
    D={}
    for name,arr in [('first',l0),('last',l1)]:
        dic=defaultdict(list)
        for a in arr:
            q=canonical(a['segmentation'][0])
            if q:dic[q].append((int(a['category_id']),a.get('car_id')))
        D[name]={q:v[0] for q,v in dic.items() if len(v)==1}
    ids=[a.get('car_id') for a in ca];occ=Counter(a.get('car_id') for a in l1 if a['category_id']==1);labs={};q=Counter()
    for geom in D['first'].keys()&D['last'].keys():
        s,i=D['last'][geom]
        if s!=1:continue
        typ='arrival' if D['first'][geom][0]==0 else 'stable';q[typ+'_spots']+=1
        if isinstance(i,int) and i>=0 and occ[i]==1 and ids.count(i)==1:labs[ids.index(i)]=typ
        else:q[typ+'_nolink']+=1
    return labs,q
def main():
    F,_=inputs();res=json.loads((O/'results.json').read_bytes());props=json.loads((C/'proposals.json').read_bytes());assert sha((C/'proposals.json').read_bytes())==res['frozen']
    pairs=views=off=0
    for co in PIN:
        src,pr,field=source(co)
        for g,rs in src.items():
            ids=[(None,0,str(k),1) for r in rs for k in r['id']];sp,_=data_for(g,ids,'spots');ca,_=data_for(g,ids,'cars');im={r['id']:r for r in all_images(g)};B=np.asarray(F[g]['anchors'])*[1280,720,1280,720];ac={k:Counter() for k in 'BGL'};truth=Counter()
            for r,s,choices in zip(rs,pr[g],props[co][g],strict=True):
                k0,k1=map(str,r['id']);bb=[z[field] for z in s];propsg=set(range(len(bb[1])))-set(links(*bb).values());propb={j for i,j in links(B,bb[1]).items() if s[0]['states'][i]=='clear' and s[1]['states'][i]=='occupied'}
                gray=[]
                for k in r['id']:
                    _h,_px,frame=read(im[k]);gray.append(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype(float))
                df=gray[1]-gray[0];propl={j for j in propsg if vision(df,bb[1][j])};assert all(set(choices[k])==z for k,z in [('B',propb),('G',propsg),('L',propl)])
                zone,ann=ca[k1];lab,partial=tag_ann(sp[k0][1],sp[k1][1],ann);truth.update(partial);ab=[]
                for a in ann:
                    x,y,w,h=a['bbox'];ab.append((x,y,x+w,y+h))
                inside=lambda box:zone is None or zone[0]<=(box[0]+box[2])/2<=zone[0]+zone[2] and zone[1]<=(box[1]+box[3])/2<=zone[1]+zone[3]
                dx=[i for i,b in enumerate(bb[1]) if inside(b)];ax=[i for i,b in enumerate(ab) if inside(b)];hit={dx[i]:ax[j] for i,j in links([bb[1][i] for i in dx],[ab[j] for j in ax]).items()}
                for i,name in lab.items():
                    if i not in ax:truth[name+'_outside']+=1
                    else:truth[name]+=1;truth[name+'_detected']+=int(i in hit.values())
                for k,z in [('B',propb),('G',propsg),('L',propl)]:
                    for j in z:
                        if j not in dx:ac[k]['outside']+=1;continue
                        ac[k]['issued']+=1
                        ac[k][lab.get(hit[j],'other_car') if j in hit else 'no_car_link']+=1
                pairs+=1;views+=2;off+=len(propsg)
            t=res['cohorts'][co][g];assert all(dict(ac[k])==dict(t['arms'][k]) for k in ac) and dict(truth)==dict(t['truth'])
    audit=dict(mismatches=0,compared_pairs=pairs,images=views,visual_recalculations=off);dump(O/'audit.json',audit);print(audit)
if __name__=='__main__':main()

