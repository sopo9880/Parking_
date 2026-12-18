ARMS='OMSJX'
def mix(lo,group,hi,highgroup,k):
 if len(lo)!=3 or len(group)!=3 or k not in (0,1,2):raise ValueError('three slots required')
 def add(z,v):return [v if i==k else x for i,x in enumerate(z)]
 return dict(O=list(lo),M=list(group),S=add(lo,hi),J=add(group,highgroup),X=add(group,hi))
def calc(d):
 from collections import Counter
 f=d['field'];q={}
 for a in ARMS:
    c=Counter()
    for v in d['public'][a].values():c.update(v)
    def fmt(t):return {**t,**{'f'+k:2*t['t'+k]/(t['gt']+t['pred']) if t['gt']+t['pred'] else 0 for k in ('50','75')}}
    q[a]={'all':fmt(c),**{k:fmt(v)for k,v in d['public'][a].items()}}
 m,s,j=f['M'],f['S'],f['J'];flags=[j['ae']<=.9*s['ae'] and j['ae']<m['ae'],j['joint']>=max(3,s['joint']),j['false_change']<=m['false_change'],j['p20']>=max(s['p20'],m['p20']),q['J']['all']['f50']>=q['S']['all']['f50'] and all(q['J'][k]['f50']>=q['S'][k]['f50']-.005 for k in d['public']['J']),q['J']['all']['f75']>=q['S']['all']['f75']-.002]
 return dict(field=f,public=q,criteria=flags)

