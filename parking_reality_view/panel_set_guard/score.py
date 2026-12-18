from pathlib import Path
import os,json,hashlib,itertools
from policy import pick,stat
from pg_stats import calc
P=Path(__file__).resolve().parent;S=Path(os.environ['LOCALAPPDATA'])/'ParkingPanelSetGuard20261218';O=P.parent/'reports/panel-set-guard'
def independent(v):
 w=[z[1] for z in v];perms=sorted((-sum(w[j][slot] for j,slot in enumerate(p)),p) for p in itertools.permutations(range(3)));l=[q[0] for q in v];pairs=[(i,p) for p in range(3) for i,t in enumerate(l) if t==p and sum(z==p for z in l)==1];g=[dict(pairs).get(i,-1) for i in range(3)];e=g.copy()
 if len(pairs)==2:row=next(i for i in range(3) if i not in dict(pairs));e[row]=next(k for k in range(3) if k not in g)
 return dict(F=list(perms[0][1]),L=l,G=g,E=e)
def main():
 raw=(S/'private-votes.json').read_bytes();seal=json.loads((S/'private-seal.json').read_bytes());assert hashlib.sha256(raw).hexdigest()==seal['hash'];d={a:{k:{} for k in 'FLGE'} for a in 'NDUR'};checks=0
 for arm,y,v,changed in json.loads(raw):
    p=pick(v);assert p==independent(v)
    for k,g in p.items():
        r=stat(g,y,changed);assert r['wrong']==sum(a!=b for a,b in zip(g,y) if a in (0,1,2));assert r['absent']==len({a for a in g if a>=0 and a not in y});checks+=1
        for n,t in r.items():d[arm][k][n]=d[arm][k].get(n,0)+t
 public=dict(by=d,checks=checks,code=seal['code']);out=calc(d)
 for n,x in [('measurements',public),('summary',out)]:(O/(n+'.json')).write_text(json.dumps(x,indent=1)+'\n','utf8',newline='\n')
 print('criteria',out);print({a:{k:[x['all3'],x['wrong'],x['absent'],x['double'],x['unique'],x['outside'],x['changed']] for k,x in ms.items()} for a,ms in d.items()})
if __name__=='__main__':main()

