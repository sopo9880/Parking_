from pathlib import Path
from statistics import mean
OUT=Path(__file__).resolve().parents[1]/'reports/paint-boundary'
def calculate(x):
    n,h,t,j=x;p=100*h/n if n else 0.;r=100*j/t if t else 0.
    return [round(v,4) for v in (p,r,2*p*r/(p+r) if p+r else 0.)]
def summary(d):
    cams={g:{k:calculate(a) for k,a in z['methods'].items()} for g,z in d['cameras'].items()}
    groups={'dev':cams['cam1'],'CNR':{k:[round(mean(cams['cam'+str(i)][k][j] for i in range(2,10)),4) for j in range(3)] for k in 'SMVD'},'UFPR05':cams['ufpr05']}
    c=groups['CNR'];u=groups['UFPR05'];wins=sum(cams['cam'+str(i)]['V'][2]>cams['cam'+str(i)]['S'][2] for i in range(2,10))
    diff=lambda a,b:round(a-b,4)
    dlt=[diff(c['V'][2],c['M'][2]),wins,diff(u['V'][2],u['M'][2]),diff(c['V'][1],c['M'][1]),[diff(z['V'][2],z['D'][2]) for z in (c,u)]]
    tests=[dlt[0]>=2,wins>=6,dlt[2]>=0,dlt[3]>=-2,min(dlt[4])>=8];return dict(cameras=cams,groups=groups,gates={'observed':dlt,'tests':tests,'passed':sum(tests)})

