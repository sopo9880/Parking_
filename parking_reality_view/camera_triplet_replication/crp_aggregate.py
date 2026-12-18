"""CRP01 scoring only. Prediction modules are intentionally kept at their sealed revisions."""
from collections import Counter
def calc(d):
 def rates(z):return dict(**z,f50=2*z['t50']/max(1,z['pred']+z['gt']),f75=2*z['t75']/max(1,z['pred']+z['gt']))
 per={a:{k:rates(v[a]) for k,v in d['groups'].items()}for a in 'OMSJX'};tot={}
 for a in per:
    z=Counter()
    for k in d['groups']:z.update(d['groups'][k][a])
    tot[a]=rates(z)
 x,s=tot['X'],tot['S'];g=[x['ae']<s['ae'] and x['ae']<=.95*s['ae'],all(per['X'][k]['ae']<=per['S'][k]['ae']for k in d['groups']),x['joint']>=max(1,s['joint']),x['f50']>=s['f50'] and all(per['X'][k]['f50']>=per['S'][k]['f50']-.005 for k in d['groups']),x['f75']>=s['f75']-.002,x['complete']>=max(1,s['complete'])]
 return dict(total=tot,by=per,criteria=g)

