from spio import *
from collections import Counter,defaultdict
def metrics(c):
 tp,fp,fn=c;return [tp/max(1,tp+fp+fn),tp/max(1,tp+fp),tp/max(1,tp+fn)]
def main():
 f=D/'frozen.json';assert sha(f)==(D/'seal.txt').read_text();man=json.loads(f.read_bytes());times=json.loads((D/'times.json').read_bytes());result={};crit=[]
 for sect in ('test','val'):
  mt=source_man(sect);ct=defaultdict(lambda:defaultdict(lambda:np.zeros(3,np.int64)));fp=defaultdict(lambda:np.zeros(12,np.int64));paired=Counter();extras=Counter();labs=imgs(sect,True);assert len(man[sect])==len(labs)
  for q in labs:
   name=q.name;p=D/sect/name;assert sha(p)==man[sect][name];x=np.asarray(Image.open(p));gt=np.asarray(Image.open(q));a=np.isin(ade(sect,name,mt),[42,87,93]);s=x%2==1;h=x>=2;m=dict(A=a,S=s,H=h,I=s&h);ref=gt==2;valid=gt!=11;one={}
   for k,p in m.items():
    pr=int((ref&p).sum());err=p & valid & ~ref;v=[pr,int(err.sum()),int((~p&ref).sum())];one[k]=metrics(v)[0];fp[k]+=np.bincount(gt[err],minlength=12)
    for key in ('all',name.split('_')[0]):ct[key][k]+=v
   paired['better' if one['H']>one['A'] else 'worse' if one['H']<one['A'] else 'tie']+=1;extras['H_new_ref']+=int((ref&h&~a).sum());extras['H_lost_ref']+=int((ref&a&~h).sum())
  z={t:{k:v.tolist() for k,v in st.items()} for t,st in ct.items()};rates={t:{k:metrics(v) for k,v in st.items()} for t,st in z.items()};a,s,h,i=[rates['all'][k] for k in 'ASHI'];tm=np.median(np.asarray(times[sect])[1:],0).tolist();base=z['all'];cr=[h[0]>=a[0]+.1,h[2]>=a[2]+.2,h[1]>=a[1]-.1,h[0]>=s[0]+.03,i[1]>=h[1]+.02 and base['I'][0]>=.85*base['H'][0],tm[1]<=3*tm[0]];crit.append(cr);result[sect]=dict(counts=z,rates_iou_precision_recall=rates,fp_by_reference={k:v.tolist() for k,v in fp.items()},median_512_1024_ms=tm,paired=paired,extras=extras,criteria=cr);print(sect,cr,rates['all'],tm)
 dump(O/'results.json',dict(seal=sha(f),model=MODEL_SHA,sites=result,criteria=list(map(all,zip(*crit)))))
if __name__=='__main__':main()
