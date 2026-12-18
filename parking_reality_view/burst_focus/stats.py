def calc(d):
 rates={};cc=[]
 for g,z in d['groups'].items():
    rates[g]={}
    for a,ms in z['tab'].items():
        rates[g][a]={}
        for k,q in ms.items():
            tp,fp,tn,fn=map(q.get,('tp','fp','tn','fn'));p=tp/(tp+fn) if tp+fn else None;f=fp/(fp+tn);rates[g][a][k]=dict(hit=p,false=f,ba=(1-f+p)/2 if p is not None else None)
    r=rates[g];cc.append([r['I']['C']['hit']>=.85,r['I']['C']['false']<=.05,r['I']['C']['ba']-r['I']['A']['ba']>=.15,r['N']['C']['false']<=.05,r['J']['C']['ba']>=.75,z['control_mismatch']==0]);
 checks=[all(c[i] for c in cc) for i in range(6)];return dict(criteria=checks,passed=sum(checks),rates=rates)

