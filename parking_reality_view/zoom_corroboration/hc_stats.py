def calc(d):
 out={}
 for g,ms in d['by'].items():
    st='CNR' if g.startswith('cam') else g
    if st not in out:out[st]={k:{} for k in ms}
    for k,v in ms.items():
        for n,y in v.items():out[st][k][n]=out[st][k].get(n,0)+y
 def totals(k,n):return sum(z[k][n] for z in out.values())
 def prec(st):
    v=out[st]['B'];return v['add']>0 and v['tp']>=.9*v['add'] and v['tp']>=.6*out[st]['A']['tp']
 checks=[out['pucpr']['B']['tp']>=.9*out['pucpr']['A']['tp'],prec('ufpr04'),prec('CNR'),totals('B','tp')>=totals('Q','tp')+3,totals('B','add')-totals('B','tp')<=(totals('A','add')-totals('A','tp'))*.5,all(z['B']['err']<=z['A']['err']+.15*z['A']['n'] for z in out.values())]
 return dict(by=out,criteria=checks,passed=sum(checks))

