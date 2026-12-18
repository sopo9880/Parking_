def calc(q):
 result=[]
 for g,d in q['sim'].items():
    n=d['n'];m=d['tab'];result.append([m['I']['V']['shift_hit']/n>=.90,m['G']['V']['shift_hit']/n>=.90,m['G']['V']['correct_tiles']/(4*n)>=.85,(m['G']['V']['correct_tiles']-m['G']['Z']['correct_tiles'])/(4*n)>=.25,m['L']['V']['yes']==0 and m['L']['P']['yes']>0]);
 c=[all(s[j] for s in result) for j in range(5)];r=q['natural'];total=sum(s['n'] for s in r.values());c.append(sum(s['V_delta'] for s in r.values())/total>=.85 and all(s['V_delta']/s['n']>=.70 for s in r.values()));return dict(criteria=c,passed=sum(c))

