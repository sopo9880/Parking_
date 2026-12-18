def calc(d):
 z=d['real']['B'];p=z['P'];e=z['E'];h=z['H'];u=d['synthetic']['ten'];n=p['moving'];cs=[p['slow']>0 and p['fp']==0,n>0 and p['tp']>=.60*n,p['tp']-e['tp']>=.05*n,p['tp']-h['tp']>=.02*n,p['strong']>0 and p['strong_hit']>=.90*p['strong'],u['P']['tp']>=.9*u['P']['moving'] and u['E']['tp']<=.05*u['E']['moving']];return dict(criteria=cs,passed=sum(cs))

