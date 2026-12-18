def calc(d):
 out={};crit=[]
 for st,groups in [('CNR',[g for g in d['by'] if g!='ufpr05']),('PKLot',['ufpr05'])]:
    rr={k:{n:sum(d['by'][g][k][n] for g in groups) for n in ('rows','yes','bad','good','plain')} for k in 'SVCHR'};out[st]=rr
    def bad(k):
        r=rr[k];return r['bad']/max(1,r['yes'])
    def good(k):
        r=rr[k];return r['good']/max(1,r['rows'])
    h=rr['H'];r=rr['R'];crit.append([bad('H')<=.6*bad('S'),good('H')>=good('S')-.02,bad('H')<=bad('C')-.02,good('H')>=good('C')-.02,r['yes']>=.75*r['rows'] and bad('R')<=.05,good('R')>=.9*good('H')])
 checks=[all(i) for i in zip(*crit)];return dict(by=out,criteria=checks,source_criteria=crit,passed=sum(checks))

