"""Offline report. The data allow-list never points at the experiment workspace."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'reports'/'parking-detector'


def load(name):
    return json.loads((OUT/(name+'.json')).read_bytes())


def build():
    m=load('metrics')
    x=load('scale')
    s=load('sensitivity')
    y=load('diagnostic')
    t=load('temporal')
    assert x['parent']==s['parent']==m['observation_sha256']
    assert t['parent']==y['secondary_sha']==x['observations']
    v={'coverage':load('coverage')['results'],'metrics':{k:m[k] for k in ['public','cnr_three']},
       'scale':{k:x[k] for k in ['public','aerial','cnr_three','compute','site']},
       'compute':{'detectors':load('compute')['detectors']},'temporal':{'results':t['results']},
       'diagnostic':{k:y[k] for k in ['training','missed_in_all']},'tiles':s['previous_tiles']}
    v['scale']['compute']={'detectors':v['scale']['compute']['detectors']}
    page=(HERE/'page.html').read_text('utf8')
    assert page.count('@@METRICS@@')==1
    payload=json.dumps(v,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    (OUT/'index.html').write_text(page.replace('@@METRICS@@',payload),encoding='utf8',newline='\n')
    print('Built anonymous aggregate page',len(payload))


if __name__=='__main__':
    build()
