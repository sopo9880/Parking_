def select(rows):
    pools={k:[] for k in ('cnr','day','night')}
    for i,r in enumerate(rows):
        g=('cnr' if r['source']=='cnr' and r['key'].split('/')[0]!='1' else 'day' if r['source']=='ndis' and r['key'].startswith('train/') else 'night' if r['source']=='ndis' and r['key'].startswith('validation/') else None)
        if g:pools[g].append((r['pixel'],i))
    p={g:[i for _,i in sorted(v)[:30]] for g,v in pools.items()};assert all(len(v)==30 for v in p.values())
    homogeneous=[('hom',g,[p[g][j],p[g][j+1],p[g][j+2]]) for g in p for j in range(0,30,3)]
    mixed=[('mix','mixed',[p[g][j] for g in p]) for j in range(30)]
    result=[v for pair in zip(homogeneous,mixed,strict=True) for v in pair]
    assert len(result)==60 and all(len(set(ids))==3 for _,_,ids in result) and len(set(i for _,_,ids in result for i in ids))==90
    return result
def order(i,r):
    arms='SQBA'
    t=(i+r)%4
    return arms[t:]+arms[:t]

