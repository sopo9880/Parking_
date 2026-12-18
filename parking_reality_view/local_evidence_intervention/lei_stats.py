def calc(d):
 from collections import Counter
 total=Counter();z={}
 for k,t in d['groups'].items():total.update(t)
 def metrics(t):
    return dict(true_T=t['true_T']/t['true'],true_P=t['true_P']/t['true'],true_E=t['true_E']/t['true'],false_E=t['false_E']/t['false'] if t['false'] else None,precision_E=t['true_E']/(t['true_E']+t['false_E']) if t['true_E']+t['false_E'] else None,other=t['lost_T']/t['other'] if t['other'] else None)
 m=metrics(total);b=d['conf_true']/(total['true_E']+total['false_E']) if total['true_E']+total['false_E'] else None
 flags=[m['true_T']-m['true_P']>=.5,m['true_P']<=.05,m['true_E']>=.75,total['false']>=15 and m['true_E']-m['false_E']>=.20,m['precision_E'] is not None and m['precision_E']-b>=.02,m['other'] is not None and m['other']<=.02]
 return dict(total=dict(total),metrics=m,by={k:metrics(t)for k,t in d['groups'].items()},confidence_precision=b,criteria=flags)
