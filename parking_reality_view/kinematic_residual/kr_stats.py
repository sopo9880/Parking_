def calc(d):
 s=d['scenes'];methods={}
 for k in 'CARKM':
    a=[v[k] for v in s.values()];row={'n':sum(v['n'] for v in a),'turn':sum(v['turn'] for v in a),'nturn_hit':sum(v['ht'] for v in a)}
    for src,den,dst in [('e','n','endpoint'),('h','moving','hit20'),('ht','turn','turn20')]:row[dst]=sum(v[src]/max(1,v[den]) for v in a)/len(a)
    for name,ids in [('am',('12','13','14','16','18','20')),('pm',('22','23','26','27','29','30'))]:row[name]=sum(s[i][k]['e']/s[i][k]['n'] for i in ids)/len(ids)
    methods[k]=row
 a,r,k=[methods[v] for v in 'ARK'];wins=sum(v['K']['e']<v['A']['e'] for v in s.values())
 checks=[k['endpoint']<=.95*a['endpoint'],k['hit20']>=a['hit20']+.01,k['turn20']>=a['turn20']+.05,wins>=8,k['endpoint']<=.98*r['endpoint'],all(k[v]<=a[v] for v in ('am','pm'))]
 return dict(methods=methods,wins=wins,criteria=checks,passed=sum(checks))
