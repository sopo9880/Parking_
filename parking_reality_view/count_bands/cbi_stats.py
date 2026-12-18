def calc(d):
    c=d['site'];pub=d['public'];m={k:{'joint':v['joint']/94,'coverage':v['panels']['hit']/282,'width':v['panels']['width']/282,'interval_score':(v['panels']['width']+60*v['panels']['outside_distance'])/282} for k,v in c.items()}
    st={k:{j:{'coverage':v['hit']/v['n'],'width':v['width']/v['n'],'interval_score':(v['width']+60*v['outside_distance'])/v['n']} for j,v in s.items()} for k,s in pub.items()}
    a,f,s=[m[k] for k in ('D','F','S')];ok=[a['joint']>=.90,a['width']<=4,f['width']>0 and a['width']<=.85*f['width'],all(v['D']['coverage']>=.95 for v in st.values()),a['joint']>=s['joint']-.02 and s['width']>0 and a['width']<=.95*s['width'],d['discrepancies']==0]
    return dict(field=m,public=st,criteria=ok,n_pass=sum(ok))

