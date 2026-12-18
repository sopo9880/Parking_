def calc(d):
 p=d['all']['125/0'];s=d['all']['250/0'];cs=[p['merge']>=10,p['merge']>0 and p['avoid']>=.5*p['merge'],p['bad_good']==0,p['kept_good']>0 and p['outside']==0,p['true_long']>0 and p['long_seen']>=.5*p['true_long'],s['merge']>0 and s['avoid']>=.5*s['merge'] and not s['bad_good']];return dict(criteria=cs,passed=sum(cs))

