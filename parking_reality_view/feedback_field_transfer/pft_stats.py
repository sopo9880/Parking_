def calc(d):
 v=d['methods'];o,r,s,g,u,q=[v[a]for a in 'ORSDUQ'];delta=s['ae']-q['ae'];f=(s['ae']-u['ae'])/delta if delta else None
 return dict(methods=v,room=delta,recovered=f,criteria=[u['ae']<=.95*s['ae'] and u['ae']<s['ae'],u['ae']<=min(r['ae'],g['ae']),u['joint']>=s['joint'],u['positions']['20']>=s['positions']['20']+1 and u['positions']['12']>=s['positions']['12'],u['false_change']<=min(s['false_change'],o['false_change']),f is not None and f>=.25])
def at(t,gt,low,high):
 order=[(t+i)%3 for i in range(3)];return min(order,key=lambda j:abs(high[j]-gt[j])-abs(low[j]-gt[j]))
def join(low,high,k):return [high[j]if j==k else low[j]for j in range(3)]

