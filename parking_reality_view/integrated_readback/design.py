"""Pure selection / order rules, no private input required for unit tests."""
def choose(groups):
    pick={}
    for key in ('c','d','n','u'):
        v=sorted(groups[key]);s=0 if key=='n' else 30
        if len(v)<s+30:raise ValueError('short pool: '+key)
        pick[key]=[i for _,i in v[s:s+30]]
    if len({i for v in pick.values() for i in v})!=120:raise ValueError('duplicate')
    return [(lab,[pick[k][j] for k in lab]) for j in range(30) for lab in ('cdn','cud')]
def order(i,r):
    arr='SRG';s=(i+r)%3;return arr[s:]+arr[:s]
def packet(boxes,masks):
    if len(boxes)!=len(masks):raise ValueError('invalid alignment')
    sel=[j for j,m in enumerate(masks) if m[2]]
    return {'boxes':[boxes[j] for j in sel],'masks':[masks[j] for j in sel]}
