def measures(cells,p):
 total=sum(n for n,y in cells.values());pos=sum(y for n,y in cells.values());stats={}
 for a in 'CSLRJK':
    risk={}
    for code,(n,y)in cells.items():
       s,l,r=code
       kk={'C':'0','S':s,'L':l,'R':r,'J':s+l,'K':s+r}[a];v=p[a].get(kk,p['C']['0']);g=risk.setdefault(v,[0,0]);g[0]+=n;g[1]+=y
    bs=sum(y*(1-v)**2+(n-y)*v*v for v,(n,y)in risk.items());tp=seen=0;w=0.
    for z in sorted(risk,reverse=True):
       n,y=risk[z];tp+=y;seen+=n;w+=y*tp/seen
    stats[a]=dict(brier=bs/total if total else None,ap=w/pos if pos else None,sse=bs)
 return stats
def calc(d):
 p=d['p'];comb={};result={};wins=0
 for i,z in d['clips'].items():
    q=measures(z['cells'],p);result[i]=q
    if q['J']['brier'] is not None:wins+=int(q['J']['brier']<q['S']['brier'])
    for c,(n,y)in z['cells'].items():
       b=comb.setdefault(c,[0,0]);b[0]+=n;b[1]+=y
 q=measures(comb,p);n=sum(v[0]for v in comb.values());y=sum(v[1]for v in comb.values());ln=sum(v[0]for k,v in comb.items()if k[1]=='1');ly=sum(v[1]for k,v in comb.items()if k[1]=='1')
 flags=[n>=100 and y>=20,ln>=25 and ly>=5 and ln-ly>=5,q['S']['brier']-q['J']['brier']>=.005,q['J']['ap']-q['S']['ap']>=.03,ln>0 and n>ln and ly/ln-(y-ly)/(n-ln)>=.1,wins>=8]
 return dict(n=n,y=y,lead=ln,lead_y=ly,wins=wins,methods=q,by=result,criteria=flags)
