def calc(d):
    site={k:{'joint':v['joint']/94,'width':v['panels']['width']/282,'tight':v['tight']/94,'coverage':v['panels']['hit']/282} for k,v in d['site'].items()}
    public={mode:{s:{k:{'coverage':z['hit']/z['n'],'width':z['width']/z['n']} for k,z in vs.items()} for s,vs in a.items()} for mode,a in d['public'].items()}
    k=site['K'];checks=[k['joint']>=.9,k['width']<=4,k['width']<=site['D']['width']*.75,all(v['K']['coverage']>=.95 for v in public['natural'].values()),all(v['K']['coverage']>=.85 for v in public['thinned'].values()),k['joint']>=site['N']['joint']-.02 and k['width']<=site['N']['width']*.95]
    return dict(field=site,public=public,criteria=checks,passed=sum(checks))
