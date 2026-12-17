"""Validate the complete RC01 public release using just the Python standard library."""
import argparse, math, re, sys
from settings import (HERE, REPORT, ROOT, need, digest, get, SCENES, VIEWS, METHODS,
                      KINDS, code_pins, manifest, offline)
from decision_rc import results
from tables_rc import text
from exhibit_rc import html, study

MANIFEST=REPORT/'sha256sums.txt'
SRC=""".gitattributes README.md PROTOCOL_ko.md FREEZE_ko.md settings.py predict.py rows.py
measure_rc.py decision_rc.py audit_rc.py test_rows.py tables_rc.py diagram.py exhibit_rc.py
animation.js render_rc.py check_bundle.py""".split()
ART=""".gitattributes README.md inventory.md validation.md journal.md tables.md
dev-audit.json dev-counts.json dev-results.json dev-seal.json
test-audit.json test-counts.json test-results.json test-seal.json
demo.json index.html screen.json RC01.mp4 RC01.png""".split()


def inventory():
    paths=[]
    for folder,files in ((HERE,SRC),(REPORT,ART)):
        expected={folder/p for p in files}
        actual={p for p in folder.iterdir() if p.name!='__pycache__' and p!=MANIFEST}
        need(actual==expected,('files',expected^actual))
        need(all(not p.is_symlink() and p.is_file() and p.stat().st_size>0 for p in actual),'type')
        paths.extend(actual)
    return sorted(paths,key=lambda p:p.relative_to(ROOT).as_posix())


def validate_public(d):
    if isinstance(d,dict):
        for k,v in d.items():
            need(k.lower() not in {'token','agent_token','frame_token','instance','instances','agents',
                 'coords','world','heading','camera','position','coordinate','points','polygon',
                 'corners','frame','tracks','image','sensor','plate','bbox','path','trajectory'},'private field')
            validate_public(v)
    elif isinstance(d,list):
        need(len(d)<=44,'list size')
        for v in d:
            validate_public(v)
    elif isinstance(d,str):
        need(d=='h264' or bool(re.fullmatch('[0-9a-f]{64}',d)),'unexpected string')
    elif isinstance(d,float):
        need(math.isfinite(d),'finite')
    else:
        need(isinstance(d,int) or d is None,'unexpected value')


def verify_stage(stage):
    data,pins,doc,rec=(get(stage+'-'+k) for k in ('counts','seal','results','audit'))
    for x in (data,pins,doc,rec):
        validate_public(x)
    need(pins['code']==code_pins(),'code fingerprints')
    need(set(data)==set(pins['scenes'])==set(map(str,SCENES[stage])),'scenes')
    a=rec['audit']
    for scene,views in data.items():
        need(set(views)==set(VIEWS[stage])==set(pins['scenes'][scene]),'views')
        for j,cases in views.items():
            seal=pins['scenes'][scene][j]
            need(set(cases)==set(KINDS)==set(seal['samples']) and len(seal['arrays'])==64,'seal')
            for k,case in cases.items():
                g,z,b=case['scope'],case['methods'],case['both']
                need(set(z)==set(METHODS) and set(b)==set(METHODS)-{'R'},'methods')
                need(all(type(x)==int and x>=0 for row in [g,b,*z.values()] for x in row.values()),'raw counts')
                need(g['seen']+g['missing']==g['cells']==364 and g['natural']<=g['missing'],'scope')
                need(g['direct']<=g['seen']<=g['input']==seal['samples'][k]<=g['pre'],'input')
                for m,v in z.items():
                    need(v['pred']==sum(v[x] for x in ('hit','seen','repeat','edge','outside')),'accounting')
                    need(v['lane']<=v['outside'] and v['strict']<=v['hit']<=g['missing'],'subsets')
                    need(v['natural']<=min(v['hit'],g['natural']),'empty')
                    need(g['direct']+v['hit']<=v['whole']<=g['cells'],'whole')
                    if m!='R':
                        need(b[m]<=min(z['R']['hit'],v['hit']),'intersection')
                need(b['V']==z['V']['hit'] and z['V']['lane']<=z['R']['lane'],'veto')
    need(results(data,stage)==doc,'aggregate replay')
    n=len(SCENES[stage])*len(VIEWS[stage])
    need(a['views']==n and a['sensors']==n*len(KINDS) and a['methods']==a['sensors']*len(METHODS),'audit')
    need(a['changed_targets']==a['mismatches']==0,'conflict')
    groups=doc['pooled'].values()
    need(a['quads']==sum(g['scope']['input'] for g in groups),'quads')
    need(a['suggestions']==sum(v['pred'] for g in groups for v in g['methods'].values()),'outputs')
    for key,x in rec['distinct_reference_cells'].items():
        need(x['two_views_or_times']<=x['unique']<=min(364,x['samples']),'independence')
    if stage=='test':
        need(a['contrasts']==8 and a['draws']==729,'contrasts')
        need(doc['decision']==dict(R=False,V=True),'outcome')
    return a['methods']


def verify(create=False,quick=False):
    need(len(manifest())==110,'data')
    count=sum(verify_stage(stage) for stage in SCENES)
    need((REPORT/'tables.md').read_bytes()==text().encode(),'tables')
    meta=get('screen')
    validate_public(meta)
    toy=get('demo')
    validate_public(toy)
    need(sorted(toy['O']+toy['R'])==list(range(44)) and set(toy['R'])-set(toy['V'])=={5,16,27,38},'demo')
    need((REPORT/'index.html').read_bytes()==html().encode(),'HTML')
    need(sum(len(k['options']) for k in study())==meta['choices']==17,'choices')
    need(len(meta['dimensions'])*meta['choices']==meta['states']==102 and meta['errors']==meta['network']==0,'screen')
    need(all(meta[k] for k in ('slider','play','keyboard')),'controls')
    need(meta['video']==dict(audio=False,codec='h264',decoded=True,fps=30,frames=4050,height=900,seconds=135,width=1600),'movie')
    files=inventory()
    value=''.join(digest(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in files).encode()
    if create:
        MANIFEST.write_bytes(value)
    need(not MANIFEST.is_symlink() and MANIFEST.read_bytes()==value,'manifest')
    print('RC01',len(files),'hashes;',count,'cases; R fails / V secondary passes; OK',flush=True)


if __name__=='__main__':
    sys.addaudithook(offline)
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    verify(p.parse_args().write)
