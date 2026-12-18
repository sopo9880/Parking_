def rates(z):
 out={}
 for a,ms in z.items():
    out[a]={}
    for k,v in ms.items():
        tp,fp,tn,fn=map(v.get,('tp','fp','tn','fn'));hit=tp/(tp+fn) if tp+fn else None;bad=fp/(fp+tn) if fp+tn else None;out[a][k]=dict(hit=hit,bad=bad,ba=(hit+1-bad)/2 if hit is not None and bad is not None else None)
 return out
def calc(d):
 by={k:rates(v['t']) for k,v in d['groups'].items()};criteria=[]
 for z in by.values():criteria.append([z['N']['M']['bad']<=.05,z['B']['M']['ba']>=.9,z['X']['M']['ba']>=.8,z['X']['M']['ba']-z['X']['Q']['ba']>=.1,z['D']['M']['bad']<=.05,z['X']['M']['bad']<=.05]);
 cc=[all(s[j] for s in criteria) for j in range(6)];return dict(rates=by,criteria=cc,passed=sum(cc))

