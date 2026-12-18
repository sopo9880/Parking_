def f1(q):return 2*q['tp']/(q['pred']+q['truth']) if q['pred']+q['truth'] else 0
def calc(d):
 z={}
 for c,m in d['cameras'].items():
    for k,q in m.items():
        u=z.setdefault(k,{});
        for t,x in q.items():u[t]=u.get(t,0)+x
 k,c,p=(z[a] for a in 'KCP');n=c['n'];cs=[c['static_wrong']==p['static_wrong']==0 and k['static_wrong']>0,k['err']>0 and c['err']<=.85*k['err'],c['exact']-k['exact']>=.10*n,f1(c)>=f1(k)-.01,c['moving']>=10 and c['sign']>=.75*c['moving'],(p['err']>0 and c['err']<=.95*p['err']) or f1(c)>=f1(p)+.02];return dict(total=z,f1={a:f1(v) for a,v in z.items()},criteria=cs,passed=sum(cs))

