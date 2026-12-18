from common import *
from states import transition_status
sys.path.insert(0,str(R/'annotation_crosscheck'));from compare import region,match,allowed
from anchor_data import data_for
from functools import lru_cache
def assignments(B,info):
    zone,anns=info;s=[]
    for a in anns:
        k=tuple(a['segmentation'][0]);r=region(k,int(a['category_id']))
        if r is not None and allowed(r[0],zone):s.append((r,k))
    centers=(B[:,:2]+B[:,2:])/2;ix=[i for i,c in enumerate(centers) if allowed(c,zone)]
    pred=match([centers[i] for i in ix],[r[0] for r,k in s],np.array([r[1] for r,k in s])[None,:])
    return {ix[i]:(s[j][0][2],s[j][1]) for i,j in pred.items()}
@lru_cache(maxsize=8192)
def same(p,q):
    pp=[np.array(v).reshape(-1,2).round().astype(np.int32) for v in (p,q)]
    l,t=np.maximum(0,np.vstack(pp).min(0));r,b=np.minimum([1280,720],np.vstack(pp).max(0)+1)
    a=[]
    for x in pp:
        canvas=np.zeros((b-t,r-l),np.uint8);cv2.fillPoly(canvas,[x-[l,t]],1);a.append(canvas)
    union=np.count_nonzero(a[0]|a[1]);return union>0 and 5*np.count_nonzero(a[0]&a[1])>=4*union
def endpoints(g,records):
    keys=[(None,0,str(k),1) for row in records for k in row['id']];return data_for(g,keys,'spots')
def main():
    plan=json.loads((C/'pairs.json').read_bytes());pred=json.loads((C/'pred.json').read_bytes());assert sha((C/'pairs.json').read_bytes())==pred['plan'];F,_=inputs();res={};criteria=[]
    for g,v in plan.items():
        info,h=endpoints(g,v);B=np.asarray(F[g]['anchors'])*[1280,720,1280,720];gt=Counter();ct={k:Counter({u:0 for u in ('occupied','withhold','clear')}) for k in ['transition','stable']};paired=[];days=set();gaps=[]
        for row,last in zip(v,pred['sites'][g],strict=True):
            days.add(tuple(row['day']));gaps.append(row['gap']);j,k=map(str,row['id']);a,b=[assignments(B,info[h]) for h in (j,k)];fr={'transition':[],'stable':[]}
            for i,s in enumerate(last[0]['states']):
                if s!='clear':continue
                gt['start_issued']+=1
                if i not in a:gt['start_unmatched']+=1;continue
                if a[i][0]!=0:gt['start_already_occupied']+=1;continue
                if i not in b or not same(a[i][1],b[i][1]):gt['no_comparable_end']+=1;continue
                cat=transition_status(b[i][0]);post=last[1]['states'][i];ct[cat][post]+=1;fr[cat].append(post!='clear')
            if all(fr.values()):paired.append(float(np.mean(fr['transition'])-np.mean(fr['stable'])))
        tr,st=ct['transition'],ct['stable'];T=sum(tr.values());S=sum(st.values());q=[len(v)>=40 and len(days)>=8,T>=20,T>0 and tr['clear']<=.15*T,S>0 and st['clear']>=.90*S,tr['withhold']>=3,S>0 and st['withhold']<.02*S];criteria.append(q);res[g]=dict(pairs=len(v),dates=len(days),min_seconds=min(gaps),max_seconds=max(gaps),opportunities=gt,end=ct,paired_n=len(paired),paired_diff_sum=sum(paired),criteria=q,spot_sha=h)
    out=dict(sites=res,criteria=[all(col) for col in zip(*criteria)],frozen_pairs=pred['plan'],frozen_predictions=sha((C/'pred.json').read_bytes()));dump(O/'results.json',out);print(out)
if __name__=='__main__':main()

