from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'reports/arrival-queue'
def percentile(v,p):
    s=sorted(v);j=(len(s)-1)*p;i=int(j);return s[i]+(s[min(i+1,len(s)-1)]-s[i])*(j-i)
def evaluate(d):
    output={}
    for h,rs in d['rates'].items():
        output[h]={}
        for k,z in rs.items():
            a=z['counts'];output[h][k]={'available':a['yes']/a['asked'],'processed':a['done']/a['offered'],'p95_end_ms':percentile(z['latency'],.95),'cell_mae':a['cell_abs']/a['cell_n'] if a.get('cell_n',0) else None,'common_cell_mae':a['common_abs']/a['common_n'] if a.get('common_n',0) else None,'min_cam_retention':min(v/80 for v in z['processed_per_camera'])}
    a=output['35']['A'];f=output['35']['F'];q=output['35']['Q'];ok=[a['available']-f['available']>=.2,output['5']['A']['available']>=output['5']['F']['available']-.02,a['p95_end_ms']<=.8*f['p95_end_ms'],a['min_cam_retention']>=.5,a['available']-q['available']>=.05,d['different_digests']==0 and d['unique_inputs']==240]
    return dict(rates=output,criteria=ok,n_pass=sum(ok))
