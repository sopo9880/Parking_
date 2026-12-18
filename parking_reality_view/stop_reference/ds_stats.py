def f1(z):
 den=2*z['tp']+z['fp']+z['fn'];return 2*z['tp']/den if den else 0.
def calc(d):
 a=d['real'];v=d['vs'];s=d['synthetic'];n=[r['long'] for r in a.values()];cs=[all(v[k]['match']>=.75*max(a['A']['long'],a[k]['long']) for k in 'TN'),min(n)>0 and max(n)<=1.25*min(n),all(q['candidate']>0 and q['merge']>=.1*q['candidate'] for q in a.values()),all(q['bad_good']==0 for q in a.values()),f1(s['jitter']['T'])>=.9 and all(f1(z)>=.95 for z in s['clean'].values()),s['cycle']['N']['positives']>=.95*s['cycle']['N']['valid'] and s['cycle']['T']['positives']==0];return dict(criteria=cs,passed=sum(cs))

