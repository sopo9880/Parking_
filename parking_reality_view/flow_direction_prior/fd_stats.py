def calc(d):
    out={}
    for k in 'CAFM':
        rows=[v[k] for v in d['scenes'].values()];out[k]=dict(endpoint=sum(r['e']/r['n'] for r in rows)/len(rows),hit20=sum(r['h']/max(1,r['moving']) for r in rows)/len(rows),turn20=sum(r['ht']/max(1,r['turn']) for r in rows)/len(rows),n=sum(r['n'] for r in rows),moving=sum(r['moving'] for r in rows),turn=sum(r['turn'] for r in rows),direct_hit=sum(r['h'] for r in rows),turn_hit=sum(r['ht'] for r in rows))
    c,a,m=[out[k] for k in 'CAM'];gain=sum(v['M']['e']<v['C']['e'] for v in d['scenes'].values());supported=sum(v['supported'] for v in d['scenes'].values())/sum(v['C']['n'] for v in d['scenes'].values())
    crit=[m['endpoint']<=.95*c['endpoint'],m['endpoint']<a['endpoint'],m['hit20']>=c['hit20']+.03,m['turn20']>=c['turn20']+.05,gain>=8,supported>=.3]
    return dict(methods=out,wins=gain,supported=supported,criteria=crit,passed=sum(crit))
