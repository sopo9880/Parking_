"""Offline published-bundle checker. Plain run: Python standard library, no photos or checkpoints."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct

from measures import GROUPS,LOC,CHANGE,BOOT,SEED,intervals,gates,precision,delta
from render import article,SECONDS,SIZES,OPTIONS
from tables import report

CODE=Path(__file__).resolve().parent
ROOT=CODE.parent
OUT=ROOT/'reports'/'reveal-detector'
MANIFEST=OUT/'sha256sums.txt'
SOURCE=set(('.gitattributes README.md PROTOCOL_ko.md MEASUREMENT_ko.md EXCHANGE_ko.md NULL_ko.md '
           'associate.py audit.py calibrate.py check_bundle.py common.py exchange.py failure.py fit.py '
           'inputs.py inspect_local.html measures.py network.py nuisance.py predict.py render.py score.py '
           'stream.py tables.py test_exchange.py test_failure.py test_inspector.py test_nuisance.py '
           'test_score.py test_sr.py test_stream.py viewer.template').split())
RESULT=set(('.gitattributes README.md SR01.mp4 SR01.png S-fit.json T-fit.json audit.json calibration.json '
           'challenge.json dev-config.json dev-seal.json exchange.json failure.json index.html inventory.md '
           'journal.md metrics.json runtime.json screen.json split.json tables.md test-config.json test-seal.json '
           'validation.md x-config.json x-seal.json').split())


def require(ok,note):
    if not ok:
        raise ValueError(note)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fingerprint(name):
    return digest(OUT/(name+'.json'))


def unique(values):
    d=dict(values)
    require(len(values)==len(d),'duplicate JSON key')
    return d


def read(name):
    return json.loads((OUT/(name+'.json')).read_bytes(),object_pairs_hook=unique,
                      parse_constant=lambda x: require(False,'bad float'))


def matches(items):
    for name,h in items.items():
        require(name in SOURCE and digest(CODE/name)==h,'code changed: '+name)


def check_seals():
    split=read('split')
    matches(split['code'])
    s=split['splits']
    require(split['overlap']==0 and len(split['hash'])==12,'source separation')
    require([(s[k]['pairs'],s[k]['images']) for k in ('train','dev','test')]==
            [(768,1532),(269,273),(5750,6332)],'split lengths')
    for k in ['S','T']:
        t=read(k+'-fit')
        cfg=t['config']
        matches(cfg['codes'])
        require(cfg==read('T-fit')['config'] and cfg['split']==fingerprint('split') and
                cfg['epochs']==len(t['history'])==18 and cfg['seed']==SEED and
                t['parameters']==153798 and t['head']==k,'training')
        require(cfg['count']['pairs']+cfg['count']['invalid_pair']==s['train']['pairs'],'selection')
    for part in ('dev','test'):
        name=part+'-config'
        c=read(name)
        proof=read(part+'-seal')
        matches(c['code'])
        require(c['stage']==part and c['split']==fingerprint('split') and
                proof['n']==s[part]['pairs'] and proof['groups']==s[part]['by_source'] and
                c['head']=={k:fingerprint(k+'-fit') for k in 'ST'} and proof['config']==fingerprint(name),
                'inference link')
        require(proof['samples']==(384 if part=='test' else 0),'synthetic sample')
    dev=read('calibration')
    require(c['dev']==dev['dev']==fingerprint('dev-seal') and c['cut']==fingerprint('calibration')
            and dev['valid']==238 and dev['n']==269,'development seal')
    require(dev['cut']=={'B':.3,'C':.3,'S':.35,'T':.25,'allS':.65,'allT':.55},'cuts')
    for k,grid in dev['grid'].items():
        for v in grid:
            vals=list(v['dev'].values())
            require(len(vals)==2,'groups')
            mean=sum(2*d['hits']/(d['gt']+d['pred']) for d in vals)/2
            require(abs(v['mean_f1']-mean)<1e-14,'changed dev score')
        require(max(grid,key=lambda v:(v['mean_f1'],v['cut']))['cut']==dev['cut'][k],'selector')


def tally(rows):
    v=Counter()
    for row in rows:
        v.update(row)
    return dict(v)


def sane(r):
    require(all(type(i) is int and i>=0 for i in r.values()),'count')
    require(0<=r['tight']<=r['hit']<=min(r['gt'],r['pred']),'matching counts')


def main_test(recompute):
    m=read('metrics')
    g=m['groups']
    ci=m['ci']
    proof=m['proof']
    matches(proof['code'])
    require(proof['predictions']==fingerprint('test-seal') and
            proof['thresholds']==fingerprint('calibration'),'score inputs')
    for name in GROUPS:
        r=g[name]
        block=m['day_totals'][name]
        require(r['counts']['pairs']==read('test-seal')['groups'][name] and
                r['counts']['valid']+r['counts']['id_skipped']==r['counts']['pairs'],'pair count')
        for kind in ('in','out','loc'):
            methods=LOC if kind=='loc' else CHANGE
            require(set(r[kind])==set(methods) and len({e['gt'] for e in r[kind].values()})==1,
                    'arm mismatch')
            for key in methods:
                t=r[kind][key]
                sane(t)
                if name=='cnr':
                    require(tally(c[kind][key] for c in m['camera'].values())==t,'camera total')
                if kind=='loc':
                    require(t['tiny_hit']<=t['tiny_gt'] and t['fresh_tiny_hit']<=t['fresh_hit'],'size')
                    if key in 'LA':
                        i=r['loc']['I']
                        require(t['gain']==t['hit']-i['hit']==t['newly_matched']-t['displaced'] and
                                t['add']==t['pred']-i['pred'],'addition')
                else:
                    require(t['pred']==t['hit']+t['false_persistent']+t['duplicate']+t['other'],'FP')
                    require(all(t[k]==t['replacement_'+k]+t['open_'+k] for k in ('gt','hit')),
                            'opportunities')
                    if key in 'BCT':
                        require([sum(d[kind][key][j] for d in block) for j in range(3)]==
                                [t['hit'],t['gt'],t['pred']],'daily sum')
            if kind!='loc':
                for v in ci[name][kind].values():
                    require(0<v['valid']<=BOOT and -1<=v['lower']<=v['upper']<=1,'confidence interval')
        for arm in CHANGE:
            t=m['stress'][name][arm]
            sane(t)
            for key in ('gt','hit'):
                require(t[key]==sum(t[a+'_'+key] for a in ('hidden','partial','untouched','edge')),
                        'occlusion partition')
    if recompute:
        require(intervals(m['day_totals'])==ci,'bootstrap replay')
    verdict=gates(g,ci)
    require(m['gate']==verdict and not verdict['tiny'] and not verdict['appearance'],'decisions')
    a=read('audit')
    matches({'audit.py':a['code']})
    t=a['checks']
    require(a['metrics']==fingerprint('metrics') and a['differences']==0 and
            t['valid']==sum(c['counts']['valid'] for c in g.values())==5704 and
            t['windows']==5750 and t['tables']==t['windows']*len(LOC)+(2*t['valid']+384)*len(CHANGE)
            and t['fields']==2*t['graphs']==4*t['tables']==421008,'graph audit')


def follow_test(recompute):
    config=read('x-config')
    s=read('x-seal')
    x=read('exchange')
    matches(config['code'])
    require(config['primary']==fingerprint('test-seal') and config['head']==fingerprint('T-fit')
            and config['cut']==fingerprint('calibration') and s['cfg']==fingerprint('x-config')
            and x['proof']==fingerprint('x-seal'),'X linkage')
    count=s['calendar']
    require(s['n']==count['first']+count['last']==count['neighbors']-count['gap']-count['no_record']
            ==x['windows']+x['skip']==1630 and x['counts']['frames']==s['images']==1729
            and len(x['days'])==10 and len(x['cameras'])==9,'X coverage')
    a=x['total']
    for op,arms in a.items():
        for k,v in arms.items():
            sane(v)
            for group in ('cameras','subsets'):
                require(v==tally(r[op][k] for r in x[group].values()),'X sum')
            if op=='swap':
                require(v==tally(d[k] for d in x['days']),'swap dates')
    require(x['verdict_comparisons']==2*sum(len(t) for t in a.values())*x['windows']==42380,
            'extra graph matches')
    diff={}
    for cam in x['cameras']:
        pool={k:tally(v['in'][k] for name,v in x['cameras'].items() if name!=cam) for k in 'XB'}
        diff[cam]=delta(pool,'X','B')
    require(x['leave_one_gain']==diff,'exclusions')
    if recompute:
        import numpy as np
        days=x['days']
        draw=np.random.default_rng(SEED).integers(0,len(days),(BOOT,len(days)))
        def replay(k):
            rows=np.array([[d[k]['gt']+d[k]['pred'],2*d[k]['hit']] for d in days])
            den,num=rows[draw].sum(axis=1).T
            return np.divide(num,den,where=den>0,out=np.full(BOOT,np.nan))
        gains=replay('X')-replay('C2')
        valid=np.isfinite(gains)
        lo,hi=np.quantile(gains[valid],[.025,.975])
        require(np.allclose([lo,hi],[x['ci']['lower'],x['ci']['upper']],rtol=0,atol=1e-12)
                and x['ci']['n']==int(valid.sum()),'X resampling')
    pair=delta(a['swap'],'X','C2')>=.05 and x['ci']['lower']>0 and precision(a['swap']['X'])>=.7
    keep=min(delta(a['in'],'X',k) for k in 'BC')>=.01 and min(
         delta(a['out'],'X',k) for k in 'BC')>=-.01 and min(diff.values())>0
    require(x['gate']==dict(pair=pair,retention=keep) and not pair and not keep,'X gates')
    f=read('failure')
    matches(f['code'])
    require(f['inputs']==fingerprint('exchange'),'diagnosis parent')
    for k,v in f['total'].items():
        require(v==tally(c[k] for c in f['cameras'].values()),'diagnosis sums')
    for key,v in list(f['cameras'].items())+[('total',f['total'])]:
        c=v['counts']
        ref=(a if key=='total' else x['cameras'][key])['swap']['X']
        require(all(c[k]==ref[k] for k in ('gt','hit','pred')) and
                sum(v['false'].values())==c['pred']-c['hit'] and
                sum(v['miss'].values())==c['gt']-c['hit'] and
                c['hit']<=c['max_linked']<=c['gt'],'X attribution')
    n=read('challenge')
    matches(n['code'])
    require(n['parent']==fingerprint('exchange') and n['control'] and
            n['total']['same']['different']==0 and len(n['total'])==5,'control')
    for mode,v in n['total'].items():
        require(v==tally(c[mode] for c in n['cameras'].values()) and v['n']==108 and
                v['X']<=v['T1']<=v['linked'] and v['before']==v['linked']+v['B_out'] and
                v['after']==v['linked']+v['B_in'] and all(v['X_'+k]==v['B_'+k]+v['X']
                for k in ('in','out')),'control arithmetic')


def outputs():
    r=read('runtime')
    matches({'stream.py':r['code']})
    require(r['model']==fingerprint('T-fit') and r['config']==fingerprint('calibration'),
            'runtime model')
    t=r['timing']
    require(0<t['p50_ms']<=t['p95_ms']<=t['max_ms']<=500 and t['le500']==t['n']==165 and
            len(r['panels'])==3 and all(k['frames']==166 and k['intervals']==165 for k in r['panels']),
            'runtime aggregate')
    require((OUT/'tables.md').read_bytes()==report(),'report not reproducible')
    require((OUT/'index.html').read_bytes()==article(),'interactive totals differ')
    for p in (OUT/'index.html',CODE/'inspect_local.html'):
        s=p.read_text('utf8')
        require("connect-src 'none'" in s and not re.search(
            r'<(?:iframe|link|embed|object)\b|<script\s+src=|\b(?:fetch|WebSocket|XMLHttpRequest)\b',s,re.I),
            'online HTML')
    screen=read('screen')
    require(screen['scenes']==OPTIONS and screen['sizes']==[list(v) for v in SIZES] and
            screen['states']==len(SIZES)*sum(OPTIONS)==192 and screen['errors']==screen['network']==0
            and screen['slider'] and screen['keyboard'],'screen')
    require(screen['video']==dict(w=1600,h=900,frames=24*SECONDS,fps=24,codec='h264',
            audio=False,seconds=SECONDS),'video stats')
    require((OUT/'SR01.mp4').read_bytes()[4:8]==b'ftyp' and
            struct.unpack('>II',(OUT/'SR01.png').read_bytes()[16:24])==(1600,900),'media')


def inventory():
    all_files=[]
    for root,names in [(CODE,SOURCE),(OUT,RESULT)]:
        found={p.name for p in root.iterdir() if p!=MANIFEST and p.name!='__pycache__'}
        require(found==names,'file list '+str(sorted(found^names)))
        for name in names:
            p=root/name
            require(p.is_file() and not p.is_symlink() and p.resolve().parent==root,'regular file')
            if p.suffix not in ('.png','.mp4'):
                content=p.read_text('utf8')
                require(not re.search(r'(?i)[a-z]:[\\/]users[\\/]|[\\/]home[\\/][^/]+[\\/]'
                                     r'|github_pat_[A-Za-z0-9_]+|gh[pousr]_[A-Za-z0-9]{24,}'
                                     r'|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----',content),'private text')
                if p.suffix=='.md':
                    for link in re.findall(r'\]\(([^ )]+)\)',content):
                        if link.startswith(('https://','#')):
                            continue
                        q=(p.parent/link.split('#')[0]).resolve()
                        require(q.is_relative_to(ROOT) and (q==MANIFEST or q.exists()),'link '+str(link))
            all_files.append(p)
    return ''.join(digest(p)+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in sorted(
            all_files,key=lambda p:p.relative_to(ROOT).as_posix())).encode()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--math',action='store_true',help='also replay paired bootstraps with numpy')
    parser.add_argument('--write',action='store_true',help='maintainer only: refresh release hashes')
    a=parser.parse_args()
    check_seals()
    main_test(a.math)
    follow_test(a.math)
    outputs()
    body=inventory()
    require(not MANIFEST.is_symlink() and MANIFEST.resolve().parent==OUT,'manifest path')
    if a.write:
        MANIFEST.write_bytes(body)
    require(MANIFEST.read_bytes()==body,'checksum list changed')
    print('OK',body.count(b'\n'),'files; 5750 + 1630 measured pairs; 384 occlusions; 540 controls;',
          'bootstrap replay' if a.math else 'standard library')


if __name__=='__main__':
    main()
