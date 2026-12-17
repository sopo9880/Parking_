"""DW01 offline inspection: replay integer evidence, controls, methods and gates with -S."""
import argparse, math, re, sys
from config_dw import (HERE, ROOT, OUT, EDGES, SPLIT, LAYOUTS, STRESS, get, need, read,
                       digest, pins, upstream, offline, name)
from summary_dw import summarize

MANIFEST=OUT/'sha256sums.txt'
SRC=""".gitattributes PROTOCOL_ko.md FREEZE_ko.md README.md witness.py config_dw.py rig.py
predict_dw.py score_dw.py audit_dw.py summary_dw.py test_dw.py demo_dw.py tables_dw.py
render_dw.py exhibit_dw.py offline.py animation.js check_bundle.py post_dw.py""".split()
ART=""".gitattributes README.md inventory.md validation.md journal.md tables.md
demo.json index.html screen.json DW01.mp4 DW01.png""".split()
ART.extend(f'{s}-{k}.json' for s in SPLIT for k in ('seal','counts','results','audit','evidence'))


def files(src,out,source_labels,artifact_labels,manifest):
    items=[]
    for folder,labels in ((src,source_labels),(out,artifact_labels)):
        expected={folder/n for n in labels}
        actual={q for q in folder.iterdir() if q.name!='__pycache__' and q!=manifest}
        need(actual==expected,('public file set',expected^actual))
        need(all(q.is_file() and not q.is_symlink() and q.stat().st_size>0 for q in actual),'file type')
        items.extend(expected)
    return sorted(items,key=lambda p:p.relative_to(ROOT).as_posix())


def inventory():
    return files(HERE,OUT,SRC,ART,MANIFEST)


def validate_public(d):
    if isinstance(d,dict):
        for k,v in d.items():
            need(k.lower() not in {'token','agent_token','frame_token','instance','coords','world',
                 'heading','camera','position','coordinate','points','polygon','corners','frame',
                 'tracks','image','sensor','plate','bbox','path','trajectory','id','xy','names'},'private field')
            if k=='frames' and v==4050 and d.get('codec')=='h264':
                need(type(v)==int,'number of frames')
            elif k in ('instances','agents','frames','scene','obstacles'):
                need(isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v),'only public file fingerprints')
            validate_public(v)
    elif isinstance(d,list):
        need(len(d)<20,'unexpected array')
        for v in d:
            validate_public(v)
    elif isinstance(d,str):
        need(d=='h264' or re.fullmatch('[a-f0-9]{64}',d),'unexpected text field')
    elif isinstance(d,float):
        need(math.isfinite(d),'nonfinite')
    else:
        need(isinstance(d,int) or d is None,'data type')


def check_media(meta):
    need(meta['network']==meta['errors']==0 and meta['states']==102 and meta['choices']==17,'viewport')
    need(len(meta['dimensions'])==6 and all(meta[k] for k in ('slider','keyboard','play')),'ui')
    need(meta['video']==dict(codec='h264',frames=4050,seconds=135,fps=30,width=1600,height=900,
                            audio=False,decoded=True),'video')


def write_or_check(paths,manifest,write):
    text=''.join(digest(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in paths)
    if write:
        manifest.write_text(text,encoding='utf8',newline='\n')
    need(manifest.read_bytes()==text.encode('utf8'),'SHA-256')
    print('checked',len(paths),'hashed files; manifest',digest(manifest))


def check_row(r,n):
    need(set(r)==set('fit inliers mass geo mm ref lag hits span peak other links accept'.split()),'schema')
    need(all(type(v)==int for v in r.values()),'integer')
    need(all(r[k] in (0,1) for k in ('fit','geo','accept')),'bits')
    need(-10<=r['ref']+(470 if n>=3 else 0)<=10 and abs(r['lag'])<=10,'lag')
    need(0<=r['hits']<=400 and 0<=r['span']<=399 and r['hits']<=r['span']+1,'window')
    need(0<=r['links']<=r['hits'] and 0<=r['other']<=r['peak']<=400000,'support')
    need(r['mm']>=-1 and (r['mm']==-1)==(not r['fit'] or n==2),'missing transform')
    if r['mm']!=1250:
        need(r['geo']==int(0<=r['mm']<1250),'spatial threshold')
    need((r['fit'] and r['mass']>=7500 and r['inliers']>=12) or
         (not r['fit'] and r['inliers']==r['mass']==r['hits']==r['peak']==0),'fit')
    # Integer ledger uses thousandths; allow only the sub-thousandth rounding ambiguity.
    d=r['peak']*5-r['other']*7
    if r['accept']:
        need(r['fit'] and r['hits']>=10 and r['span']>=12 and r['peak']>=12000 and d>=-6,'issued')
    else:
        need(r['hits']<10 or r['span']<12 or r['peak']<=12000 or d<=6,'veto')


def check_stage(stage):
    seal,rows,result,audit=(get(stage+'-'+tag) for tag in ('seal','counts','results','audit'))
    expected=upstream()
    need(seal['code']==pins() and set(seal['scenes'])==set(rows)==set(map(str,SPLIT[stage])),'source set')
    points=0
    for sn in SPLIT[stage]:
        info=seal['scenes'][str(sn)]
        need(info['inputs']=={k:expected[name(sn,k)]['sha256'] for k in
                              ('scene','agents','frames','obstacles','instances')},'input pin')
        run=rows[str(sn)]
        need(set(run)==set(info['rigs'])==set(map(str,LAYOUTS+STRESS)),'layouts')
        for k,edges in run.items():
            z=info['rigs'][k]
            need(z['centres']>0 and z['outlines']>0 and len(z['bundle'])==len(z['observed'])==64,'seal')
            need(set(edges)==set(map(str,range(5))),'edges')
            for j,r in edges.items():
                check_row(r,int(j))
                points+=162*int(r['mm']>=0)
            for i,j in [('0','3'),('1','4')]:
                a,b=edges[i],edges[j]
                need(all(a[t]==b[t] for t in ('fit','geo','mass','inliers','mm')),'same geometry')
                need(a['ref']==b['ref']+470,'time shift')
            need(edges['0']['ref']+edges['1']['ref']==edges['2']['ref'],'time composition')
    aux=get(stage+'-evidence')
    need(aux['verifier']==digest(HERE/'post_dw.py'),'forensic version')
    approved={f'{sn}-{k}-{n}':r['hits'] for sn,run in rows.items()
              for k,edges in run.items() for n,r in edges.items() if r['accept']}
    need(set(approved)==set(aux['groups']),'approved outcomes')
    for label,v in aux['groups'].items():
        need(approved[label]==v['ticks']==v['same']+v['false']+v['ghost'],'forensic split')
        need(1<=v['distinct']<=v['ticks']<=v['distinct']*v['largest'],'pairs')
        need(v['largest']+v['distinct']-1<=v['ticks'],'dominance')
    cases=len(SPLIT[stage])*15
    need(audit==dict(cases=cases,decisions=3*cases,grid_points=points,errors=0,totals=90),'audit')
    need(summarize(rows,stage)==result,'decision')
    print(stage,cases,'cases',sum(result['gates'].values()),'of',len(result['gates']),'gates met')


def verify(write=False,verbose=True):
    from exhibit_dw import html
    from tables_dw import tables
    paths=inventory()
    for p in paths:
        if p.suffix=='.json':
            validate_public(read(p))
    for stage in SPLIT:
        check_stage(stage)
    need(get('demo')==dict(anchors=36,confirmed=True,hits=40,lag=5,replay=False,wrong=0),'toy')
    check_media(get('screen'))
    need((OUT/'index.html').read_bytes()==html().encode('utf8'),'generated exhibit')
    need((OUT/'tables.md').read_bytes()==tables().encode('utf8'),'generated tables')
    write_or_check(paths,MANIFEST,write)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    sys.addaudithook(offline)
    verify(p.parse_args().write)
