import json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parents[1]/'reports'/'boundary-sketch'
def load(x):return json.loads((D/x).read_text('utf8'))
def rates(z):
    n=z['n'];return [100*z['iq']/(1e6*n),100*z['bf']/(1e6*n),100*z['under90']/n,z['bytes']/n]
def run():
    d=load('test.json');dev=load('dev.json');groups=d['groups']
    cams=sorted(k for k in groups if k.startswith('cam'))
    assert cams==['cam'+str(i) for i in range(2,10)]
    def tab(domain):
        result={}
        for t in 'BGHVLA':
            v=[rates(groups[g]['all'][t]) for g in domain]
            result[t]=np.mean(v,axis=0).round(6).tolist()
        return result
    main=tab(cams);uf=tab(['UFPR05']);a=main['A'];g=main['G'];l=main['L']
    diff=np.array([rates(groups[c]['all']['A'])[0]-rates(groups[c]['all']['G'])[0] for c in cams])
    ci=np.quantile(diff[np.random.default_rng(915).integers(0,len(cams),(10000,len(cams)))].mean(1),[.025,.975])
    metrics=[a[0]-g[0],100*(g[2]-a[2])/g[2],a[1]-g[1],100*(1-a[3]/l[3]),uf['A'][0]-uf['G'][0]]
    ok=[v>=cut for v,cut in zip(metrics,[.75,25,-.2,35,.5])]
    summary=dict(version='BS01',macro=main,transfer=uf,thresholds=[.75,25,-.2,35,.5],metrics=metrics,passed=ok,
        camera_boot_ci=ci.tolist(),decoder_checks=dev['checked']+d['checked'],camera_diff=diff.tolist(),
        counts={k:sum(z['all']['A']['n'] for z in rr['groups'].values()) for k,rr in [('dev',dev),('test',d)]})
    (D/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=1)+'\n','utf8');print(json.dumps(summary))
if __name__=='__main__':run()
