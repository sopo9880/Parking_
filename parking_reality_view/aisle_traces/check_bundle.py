"""AT01 self-contained numerical release verification; no sensor access required."""
import argparse,math,re,sys
from collections import Counter
from config_at import (HERE,OUT,ROOT,SCENES,VIEWS,KINDS,METHODS,TIMES,OPTIONS,get,read,
                       need,pins,upstream,offline,key,digest)
from judge_at import summarize
from exhibit_at import html,study
from tables_at import text

MANIFEST=OUT/'sha256sums.txt'
SRC=""".gitattributes README.md PROTOCOL_ko.md FREEZE_ko.md TRANSFER_ko.md holdout_at.py continuity_at.py config_at.py aisles.py fetch_at.py
predict_at.py judge_at.py measure_at.py audit_at.py test_at.py tables_at.py demo_at.py exhibit_at.py
animation.js render_at.py check_bundle.py""".split()
ART=""".gitattributes README.md inventory.md validation.md journal.md tables.md inputs.json
dev-audit.json dev-counts.json dev-results.json dev-seal.json
test-audit.json test-counts.json test-results.json test-seal.json
repeat-audit.json repeat-counts.json repeat-results.json repeat-seal.json
dev-forward.json test-forward.json repeat-forward.json test-continuity.json repeat-continuity.json
demo.json index.html screen.json AT01.mp4 AT01.png""".split()


def inventory():
    paths=[]
    for folder,files in ((HERE,SRC),(OUT,ART)):
        expected={folder/p for p in files}
        actual={p for p in folder.iterdir() if p.name!='__pycache__' and p!=MANIFEST}
        need(actual==expected,('files',expected^actual))
        need(all(not p.is_symlink() and p.is_file() and p.stat().st_size>0 for p in actual),'type')
        paths.extend(actual)
    return sorted(paths,key=lambda p:p.relative_to(ROOT).as_posix())


def validate_public(d):
    if isinstance(d,dict):
        for k,v in d.items():
            need(k.lower() not in {'token','agent_token','frame_token','instance','instances',
                 'coords','world','heading','camera','position','coordinate','points','polygon',
                 'corners','frame','tracks','image','sensor','plate','bbox','path','trajectory'},'nonpublic')
            validate_public(v)
    elif isinstance(d,list):
        need(len(d)<=38,'list length')
        for v in d:
            validate_public(v)
    elif isinstance(d,str):
        need(d in {'h264','10.5061/dryad.tht76hf5b','https://zenodo.org/api/records/10084683',
                    'CC0-1.0','2020-06-20'} or
             bool(re.fullmatch(r'[0-9a-f]{32}(?:[0-9a-f]{32})?|DJI_000[3-9]_(?:frames|scene|agents|instances|obstacles)\.json',d)),
             'string')
    elif isinstance(d,float):
        need(math.isfinite(d),'finite')
    else:
        need(isinstance(d,int) or d is None,'type')


def verify_case(row,c,sec,expected):
    g,l,q=row['scope'],row['routes'],row['positions']
    need(set(l)==set(METHODS) and set(q)==set(OPTIONS),'methods')
    need(all(type(x)==int and x>=0 for part in (g,*l.values(),*q.values()) for x in part.values()),'integers')
    need(g['road']==666 and g['cell']==364 and g['calibrated']==int(c['calibrated']),'map')
    need(g['natural']<=min(g['target'],g['empty'])<=max(g['target'],g['empty'])<=g['cell'],'support')
    for m,v in l.items():
        need(v['road']<=g['road'] and v['empty']<=min(v['cell'],g['empty']) and v['cell']<=g['cell'],'coverage')
        need(v['evidence']==c['counts'][str(sec)][m],'marks')
        need(v['evidence']>0 or v['cell']+v['road']==0,'no evidence')
    for k in ('cell','road','empty','evidence'):
        need(l['T'][k]<=min(l['D'][k],l['K'][k]),'containment')
    need(l['T']['evidence']==l['J']['evidence'],'placebo')
    for m,v in q.items():
        need(v['hit']<=g['target'] and v['natural']<=min(v['hit'],g['natural']),'hits')
        need(v['lane']<=v['outside'] and v['outside']+v['hit']<=v['pred'],'position error')
    for a,b in [('V','R'),('K','T'),('D','T'),('T','R'),('H','T'),('H','V'),('J','R')]:
        need(all(v<=q[b][k] for k,v in q[a].items()),'method order')
    if expected:
        need(g['target']==expected['scope']['missing'] and g['natural']==expected['scope']['natural'],'same targets')
        for m in ('R','V'):
            need(all(v==expected['methods'][m][k] for k,v in q[m].items()),'same RC01 score')


def verify_stage(stage):
    rows,report,stamp,diag=(get(stage+'-'+k) for k in ('counts','results','seal','audit'))
    for d in (rows,report,stamp,diag):
        validate_public(d)
    need(stamp['code']==pins() and set(stamp['scenes'])==set(rows)==set(map(str,SCENES[stage])),'scope')
    prior=read(ROOT/'reports'/'row-completion'/'test-counts.json') if stage=='repeat' else {}
    views=observations=0
    for i,d in rows.items():
        need(set(d)==set(stamp['scenes'][i])==set(VIEWS[stage]),'lenses')
        for j,r in d.items():
            f=stamp['scenes'][i][j]
            need(0<f['ticks']<=600 and len(f['sensor_hash'])==len(f['arrays'])==64,'readout')
            need(0<f['observations']['30']<=f['observations']['120'],'time')
            need(len(r)==len(TIMES)*len(KINDS),'windows')
            observations+=f['observations']['120']
            views+=1
            for k in KINDS:
                c=f['samples'][k]
                for sec in TIMES:
                    verify_case(r[key(k,sec)],c,sec,prior[i][j][k] if prior else None)
                need(r[key(k,30)]['scope']==r[key(k,120)]['scope'],'same scope')
                for m in ('R','V'):
                    need(r[key(k,30)]['positions'][m]==r[key(k,120)]['positions'][m],'same initial proposals')
    a=diag['audit']
    need(a['mismatches']==0 and a['views']==views and a['observations']==observations,'audit')
    need(a['cases']==views*len(TIMES)*len(KINDS) and a['road_methods']==a['cases']*len(METHODS)
         and a['candidate_methods']==a['cases']*len(OPTIONS),'case count')
    need(0<=a['wrong_links']<=a['links']<=a['observations'] and a['leave']==len(rows),'links')
    need(summarize(rows,stage)==report,'metric replay')
    for tag,d in report['pooled'].items():
        e=diag['exposure'][tag]
        need(0<e['exposed']<=e['stations']==d['scope']['road'],'exposure')
        for m in METHODS:
            need(0<=e[m+'_exposed']<=e['exposed'] and 0<=e[m+'_other']<=e['stations']-e['exposed'],'buckets')
            need(e[m+'_exposed']+e[m+'_other']==d['routes'][m]['road'],'exposure total')
    future=get(stage+'-forward')
    validate_public(future)
    need(future['verifier']==digest(HERE/'holdout_at.py') and future['plan']==digest(HERE/'TRANSFER_ko.md'),'forward code')
    omitted=set(map(str,future['skipped']))
    need(omitted.isdisjoint(future['cases']) and omitted|set(future['cases'])==set(rows),'forward split')
    summed=Counter()
    for i,d in future['cases'].items():
        need(set(d)==set(VIEWS[stage]),'future views')
        for j,f in d.items():
            need(all(type(v)==int and v>=0 for v in f.values()),'forward integers')
            need(f['again']<=f['initial']<=f['stations']==666 and f['again']+f['new']==f['future']<=666,'future windows')
            need(f['new']+f['initial']<=666,'window partition')
            for m in METHODS:
                need(f[m+'_marks']==rows[i][j]['base_120']['routes'][m]['road'],'first window')
                need(f[m+'_matched']==f[m+'_again']+f[m+'_new']<=f[m+'_marks'],'time intersection')
                need(f[m+'_again']<=f['again'] and f[m+'_new']<=f['new'],'time components')
            summed.update(f)
    need(dict(summed)==future['counts'],'forward totals')
    if not omitted:
        need(summed['initial']==diag['exposure']['base_120']['exposed'],'same measured exposure')
    if stage!='dev':
        sensitivity=get(stage+'-continuity')
        validate_public(sensitivity)
        tag=key('clean' if stage=='repeat' else 'base',120)
        need(sensitivity['source']==digest(HERE/'continuity_at.py') and set(sensitivity['cases'])==set(rows),'chains')
        combined=Counter()
        for i,cases in sensitivity['cases'].items():
            need(set(cases)==set(VIEWS[stage]),'chain views')
            for j,q in cases.items():
                need(all(type(v)==int and v>=0 for v in q.values()),'chain counts')
                rec=rows[i][j][tag]
                need(q['excluded']<=q['support']==rec['routes']['T']['evidence'],'chain points')
                need(q['mixed_chains']<=min(q['jumps'],q['through_chains']),'mixed')
                for k in ('road','cell'):
                    need(q['retained_'+k]<=q[k]==rec['routes']['T'][k],'subset')
                for k in ('hit','lane'):
                    need(rec['positions']['H'][k]==q[k]<=q['retained_'+k]<=rec['positions']['V'][k],'abstentions')
                combined.update(q)
        need(dict(combined)==sensitivity['totals'] and combined['jumps']<=a['wrong_links'],'chain sums')
    return a['cases']


def verify(create=False,quick=False):
    validate_public(get('inputs'))
    need(len(upstream())==145,'input count')
    count=sum(verify_stage(s) for s in SCENES)
    need((OUT/'tables.md').read_bytes()==text().encode(),'tables')
    meta=get('screen')
    validate_public(meta)
    toy=get('demo')
    validate_public(toy)
    need(toy==dict(K=dict(road=list(range(2,40)),rest=True),T=dict(road=list(range(5,37)),rest=False)),'synthetic')
    need((OUT/'index.html').read_bytes()==html().encode(),'HTML')
    need(sum(len(k['options']) for k in study())==meta['choices']==17,'choices')
    need(len(meta['dimensions'])*meta['choices']==meta['states']==102 and meta['errors']==meta['network']==0,'display')
    need(all(meta[k] for k in ('slider','play','keyboard')),'controls')
    need(meta['video']==dict(audio=False,codec='h264',decoded=True,fps=30,frames=4050,height=900,seconds=135,width=1600),'video')
    files=inventory()
    value=''.join(digest(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in files).encode()
    if create:
        MANIFEST.write_bytes(value)
    need(not MANIFEST.is_symlink() and MANIFEST.read_bytes()==value,'manifest')
    print('AT01',len(files),'hashes;',count,'cases; primary',get('test-results')['decision'],
          'secondary',get('repeat-results')['decision'],'OK',flush=True)


if __name__=='__main__':
    sys.addaudithook(offline)
    opt=argparse.ArgumentParser()
    opt.add_argument('--write',action='store_true')
    verify(opt.parse_args().write)
