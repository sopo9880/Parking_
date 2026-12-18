def combined(d):
 r={}
 for cam,z in d['camera'].items():
    for arm,aa in z.items():
        t=r.setdefault(arm,{});
        for k,v in aa.items():
            u=t.setdefault(k,{});
            for f,x in v.items():u[f]=u.get(f,0)+x
 return r
def calc(d):
 z=combined(d);s=z['S'];n=z['N'];ok=lambda arm:arm['A']['shift_hit']>=.90*arm['F']['n'];c=[s['F']['err']>0 and s['K']['err']<=.6*s['F']['err'],n['F']['err']>0 and n['K']['err']<=.8*n['F']['err'],n['K']['exact']-n['F']['exact']>=.1*n['F']['n'],all(ok(a) for a in (s,n)),n['A']['exact']>=n['K']['exact']-.05*n['F']['n'],n['K']['moving']>=10 and n['K']['sign']>=.65*n['K']['moving']];return dict(total=z,criteria=c,passed=sum(c))

