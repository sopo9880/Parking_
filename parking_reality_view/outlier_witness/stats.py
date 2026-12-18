def calc(x):
 q=x['pooled'];b=q['B'];s=q['S'];crit=[s['C']['fp']==0,s['N']['fp']>0 and s['C']['fp']<=.05*s['N']['fp'],b['C']['tp']>=.95*b['P']['tp'],s['C']['tp']>=.85*s['C']['moving'],s['C']['strong_hit']>=.95*s['C']['strong'],x['checked']>=3000 and x['mismatches']==0];return dict(criteria=crit,passed=sum(crit))

