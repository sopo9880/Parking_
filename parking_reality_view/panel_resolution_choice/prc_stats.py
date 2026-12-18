from collections import Counter
def calc(d):
 fs=d['field'];p={}
 for a,v in d['public'].items():
    met={}
    for ds in ['pucpr','ufpr04','all']:
        z=Counter()
        for g,x in v['src'].items():
            if ds=='all' or ds==g:z.update(x)
        met[ds]=dict(**z,f50=2*z['tp']/(z['pred']+z['gt']))
    p[a]=met
 def rel(x,y,w):return (x-y)/(x-w) if x>w else None
 frac=[rel(fs['R']['ae'],fs['S']['ae'],fs['Q']['ae']),rel(p['R']['all']['ae'],p['S']['all']['ae'],p['Q']['all']['ae'])]
 s,r,n=fs['S'],fs['R'],fs['N'];q=p['S'];base=p['R']
 gates=[d['checked'] and all(sum(fs[a]['votes'])==94 and sum(d['public'][a]['votes'])==64 for a in 'RSDQ'),s['ae']<=.9*r['ae'] and s['ae']<=n['ae'],s['joint']>=r['joint'] and all(x<=y+5 for x,y in zip(s['cam_ae'],r['cam_ae'])),s['p20']>=r['p20'] and s['false_change']<=r['false_change'],q['all']['f50']>=base['all']['f50']+.01 and all(q[g]['f50']>=base[g]['f50']-.01 for g in ('pucpr','ufpr04')),all(x is not None and x>=.4 for x in frac)]
 return dict(public=p,opportunity=frac,criteria=gates)

