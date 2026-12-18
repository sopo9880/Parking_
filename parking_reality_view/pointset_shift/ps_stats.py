import numpy as np
def calc(data):
 out={};ms='ZMVG';scenes=[data['scenes'][str(i)] for i in sorted(map(int,data['scenes']))]
 for arm in 'NJD':
    out[arm]={}
    for k in ms:
        rows=[s[arm][k] for s in scenes];z={}
        for a,b in [('ok','pairs'),('ans','pairs'),('bad','pairs'),('large','pairs'),('j32ok','j32'),('mvok','mv'),('slok','sl')]:
            rates=[r[a]/r[b] for r in rows if r[b]];z[a]=float(np.mean(rates)) if rates else None
        z['all']={l:sum(v[l] for v in rows) for l in rows[0]};out[arm][k]=z
 j,n,d=out['J'],out['N'],out['D']['G']['all'];g=j['G'];crit=[g['ok']>=.90,g['j32ok']>=j['M']['j32ok']+.10,n['G']['ok']>=.90,g['slok']>=j['Z']['slok']+.25,g['mvok']>=j['Z']['mvok']+.25,d['large']/d['pairs']<=.05]
 return dict(by=out,criteria=crit,passed=sum(crit))

