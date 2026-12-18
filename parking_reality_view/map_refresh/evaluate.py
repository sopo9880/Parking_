from prepare import *
from collections import defaultdict
from wire import simulate
def run():
 rows=inventory();hh=hashlib.sha256();clips=defaultdict(dict);gaps={}
 for i,r in enumerate(rows):
    if r['source']!='cnr':continue
    b=(LOCAL/f'{i}.json').read_bytes();hh.update(hashlib.sha256(b).digest());cam,day,t,a=json.loads(b)
    assert t not in clips[cam,day];clips[cam,day][t]=a
 assert json.loads((OUT2/'seal.json').read_bytes())['sha']==hh.hexdigest()
 groups={};nchecks=0
 for (cam,day),values in sorted(clips.items()):
    times=sorted(values);seq=[values[t] for t in times]
    for h,j in zip(times,times[1:]):gaps[str(j-h)]=gaps.get(str(j-h),0)+1
    d=groups.setdefault(cam,{})
    for kind in ('clean','iid','burst'):
     for mode in 'RCMAF':
      for t,view,c in simulate(seq,cam+'/'+day,mode,kind):
        nchecks+=1;true=np.array(seq[t]);obs=np.array(view);da=(true!=seq[t-1]) if t else np.zeros(192,bool)
        assert c[3:]==[192,int((obs==true).sum()),int(da.sum()),int((da&(obs==true)).sum()),int(((obs<2)&(obs!=true)).sum()),int((obs==3).sum())]
        for window,active in [('all',True),('warm',t>=4),('restart',8<=t<=10)]:
            if active:d.setdefault(kind+'/'+mode+'/'+window,np.zeros(9,np.int64))[:]+=c
 group={g:{k:v.tolist() for k,v in d.items()} for g,d in groups.items()}
 put(OUT2/'counts.json',canonical(dict(cameras=group,sequences=len(clips),gaps_min=gaps,decodes=nchecks,fields='frames received bytes cells equal changed changed_equal false_confident no_evidence'.split())));print(len(clips),nchecks,gaps)
if __name__=='__main__':run()

