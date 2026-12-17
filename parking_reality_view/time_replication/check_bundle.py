"""Portable, read-only checks for public integer ledgers and research decisions."""
import argparse,importlib.util,sys
from config_tr import (DW,ROOT,HERE,OUT,get,digest,read,pins,need,SPLIT,LAYOUTS,EDGES,upstream,
                       name,validate_repeat,offline)
from summary_tr import summary,outcome

spec=importlib.util.spec_from_file_location('bundle_dw',DW/'check_bundle.py')
dw=importlib.util.module_from_spec(spec)
spec.loader.exec_module(dw)
validate_public=dw.validate_public
MANIFEST=OUT/'sha256sums.txt'
SRC=""".gitattributes PROTOCOL_ko.md FREEZE_ko.md README.md config_tr.py phase.py predict_tr.py
score_tr.py summary_tr.py audit_tr.py post_tr.py test_tr.py demo_tr.py check_bundle.py
tables_tr.py exhibit_tr.py render_tr.py animation.js""".split()
ART=""".gitattributes README.md validation.md journal.md tables.md demo.json index.html
screen.json TR01.mp4 TR01.png""".split()
ART.extend(f'{s}-{label}.json' for s in SPLIT for label in ('seal','counts','results','audit','evidence'))


def inventory():
    return dw.files(HERE,OUT,SRC,ART,MANIFEST)


def ordinary(z,window,span):
    lag,hits,length,peak,other,links,valid=z
    need(-10<=lag<=10 and 0<=links<=hits<=window and hits<=length+1 and 0<=length<span,'clock')
    need(0<=other<=peak<=1000*window and valid in (0,1),'peak')
    # Original W/P/H votes are stored to three decimals after unrounded decisions.
    if valid:
        need(hits>=10 and length>=12 and peak>=12000 and 5*peak-7*other>=-6,'W rule')
    else:
        need(hits<10 or length<12 or peak<=12000 or 5*peak-7*other<=6,'W veto')


def row_check(r,n,run):
    need(set(r)==set('mm geo ref later first pool second confirm take'.split()),'row')
    need(all(type(y)==int for x in r.values() for y in (x if isinstance(x,list) else [x])),'integers')
    i,j,exchange,step=EDGES[n]
    base=run[str(2 if n==2 else i)]
    need(r['ref']==base['ref']-exchange*470 and r['later']==base['ref']+exchange*470+step,'time')
    need(-10<=base['ref']<=10 and r['mm']==base['mm']>=-1 and r['geo']==base['geo'] in (0,1),'bounds')
    if r['mm']!=1250:
        need(r['geo']==int(0<=r['mm']<1250),'geometry')
    if n==2:
        need(r['mm']==-1,'empty overlap')
    if n>=5:
        need(r['first']==base['first'],'unchanged first')
    a,b,c=r['first'],r['pool'],r['second']
    ordinary(a,400,400)
    ordinary(b,788,858)
    ordinary(c,388,388)
    phase,count,span,mass,rival,remote,valid=r['confirm']
    need(abs(phase-a[0])<=1 and 0<=count<=span+1<=356 and 0<=remote<=355,'phase')
    need(0<=mass<=90000 and 0<=rival<=90000 and valid in (0,1),'damped range')
    need(valid==int(count>=8 and span>=10 and mass>=4000 and mass>rival and remote<=7),'replication')
    need(r['take']==[a[-1],b[-1],int(a[-1] and c[-1] and abs(a[0]-c[0])<=1),a[-1]*valid],'verdict')


def provenance(e,approved):
    need(e['verifier']=={p.name:digest(p) for p in (DW/'post_dw.py',HERE/'post_tr.py')},'diagnostic')
    need(set(e['groups'])==set(approved),'diagnostic scope')
    for k,r in e['groups'].items():
        for key,n in zip(('early','late'),approved[k]):
            v=r[key]
            need(all(type(a)==int and a>=0 for a in v.values()),'evidence counters')
            need(n==v['ticks']==v['same']+v['other']+v['clutter'] and v['unique']<=v['same'],'support')
            need(bool(v['unique'])==bool(v['same']),'source count')
        need(0<=r['common']<=r['early']['unique'] and r['fresh']>=0 and
             r['common']+r['fresh']==r['late']['unique'],'distinct support')


def check(stage):
    s,rows,result,audit,evidence=[get(stage+'-'+n) for n in ('seal','counts','results','audit','evidence')]
    expected=upstream()
    need(s['code']==pins() and set(s['scenes'])==set(rows)==set(map(str,SPLIT[stage])),'set')
    validate_repeat(stage,s['scenes'])
    approved={}
    grid=0
    for sn,layouts in rows.items():
        meta=s['scenes'][sn]
        need(meta['inputs']=={k:expected[name(int(sn),k)]['sha256'] for k in
             ('scene','agents','frames','instances','obstacles')},'input SHA')
        need(set(meta['rigs'])==set(layouts)=={'0','1'},'rigs')
        for k,run in layouts.items():
            z=meta['rigs'][k]
            need(z['centres']>0 and z['outlines']>0 and len(z['observed'])==len(z['bundle'])==64,'observation')
            need(set(run)==set(map(str,range(13))),'all pairs')
            need(run['0']['ref']+run['1']['ref']==run['2']['ref'],'clock composition')
            for n,r in run.items():
                row_check(r,int(n),run)
                if int(n)<2 and r['mm']>=0:
                    grid+=162
                if r['take'][3]:
                    approved[f'{sn}-{k}-{n}']=(r['first'][1],r['confirm'][1])
    provenance(evidence,approved)
    size=len(rows)*26
    need(audit==dict(cases=size,grid_points=grid,decisions=4*size,lag_cells=63*size,phase_cells=388*size,
                     totals=100*(len(rows)+1),errors=0),'audit totals')
    need(result==summary(stage,rows),'summary')
    print(stage,size,'cases',result['replicated'],'DW01 controls',result['positive']['usable'],'positive hits')
    return result


def verify(write=False,verbose=True):
    from tables_tr import tables
    from exhibit_tr import html
    paths=inventory()
    for p in paths:
        if p.suffix=='.json':
            validate_public(read(p))
    result={stage:check(stage) for stage in SPLIT}
    status=outcome(result['june'],result['test'])
    print(sum(status.values()),'of',len(status),'criteria met')
    toy=get('demo')
    for k,expected in {'steady':[1,1,1,1],'jump':[1,1,0,0],'silent':[1,1,0,0],
                       'sparse':[1,1,0,1],'echo':[1,1,1,0]}.items():
        need(toy[k]['verdicts']==expected,'toy result')
    need(toy['echo']['peaks']==8 and toy['sparse']['votes']==10,'toy stresses')
    dw.check_media(get('screen'))
    need((OUT/'index.html').read_bytes()==html().encode('utf8'),'reader')
    need((OUT/'tables.md').read_bytes()==tables().encode('utf8'),'tables')
    dw.write_or_check(paths,MANIFEST,write)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    sys.addaudithook(offline)
    verify(parser.parse_args().write)
