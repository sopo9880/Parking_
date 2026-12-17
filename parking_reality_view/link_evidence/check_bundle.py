"""Offline LE01 public bundle checks. Does not open private media, labels, or weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
sys.dont_write_bytecode = True

import cards_le
import exhibit
import stats_le
import tables_le
from risk_le import risk

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
REPORT = ROOT / 'reports/link-evidence'
PRIOR = ROOT / 'reports/reveal-detector'
LIST = REPORT / 'sha256sums.txt'
BASE = '6f33e0979fdc2991e2533a3b4667ca913c96b5cc'
CODE = set('''.gitattributes README.md PROTOCOL_ko.md DIAGNOSIS_ko.md WITNESS_ko.md
TRANSFER_ko.md records.py prepare.py warm.py learner.py observer.py diagnosis.py
trial.py run_le.py stats_le.py audit_le.py witness.py transfer_le.py test_le.py
exhibit.py exhibit.template cards_le.py tables_le.py review_pair.py test_adapter.py
risk_le.py check_bundle.py'''.split())
AGG = set('''adapter audit base-extra base-train calibration counts dev-cost dev-seal
diagnosis extra-cost extra-seal fit-P fit-S H-seal results risk screen sources
test-cost test-seal transfer transfer-seal warm witness x-cost x-seal'''.split())
ART = {k+'.json' for k in AGG} | set('''.gitattributes README.md inventory.md tables.md
validation.md journal.md LE01.png LE01.mp4 index.html'''.split())
RESTRICTED = {'car_id','image_id','bbox','xyxy','frame_id','file_name','uid','coordinates',
              'latitude','longitude','path','zone','plate','jpg','fullname','image_path','pixel'}
METHODS = ('B','K','S','N','P')
OPS = ('in','out')


def need(ok, tag):
    if not ok:
        raise ValueError(tag)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def ref(name):
    return digest(REPORT/(name+'.json'))


def valid_json(data):
    def unique(pairs):
        out = dict(pairs)
        need(len(out) == len(pairs), 'duplicate key')
        return out
    val = json.loads(data, object_pairs_hook=unique)
    def visit(item):
        if isinstance(item, dict):
            need(not RESTRICTED.intersection(item), 'unexpected row data')
            for v in item.values():
                visit(v)
        elif isinstance(item, list):
            for v in item:
                visit(v)
        elif isinstance(item, float):
            need(math.isfinite(item), 'nonfinite')
        elif isinstance(item, str):
            need(not re.search(r'[\\/]|@|://',item), 'unexpected path in metadata')
    visit(val)
    return val


def inventory(writing=False):
    files = {}
    for folder, expected in [(SRC,CODE),(REPORT,ART)]:
        present = set()
        need(not folder.is_symlink(), 'directory link')
        for path in folder.iterdir():
            need(not path.is_symlink(), 'file link')
            if path == LIST:
                continue
            if path.name == '__pycache__' and path.is_dir():
                need(all(p.is_file() and not p.is_symlink() and p.suffix=='.pyc'
                         for p in path.iterdir()),'unexpected cache')
                continue
            need(path.name in expected and path.is_file(),'unexpected file: '+path.name)
            present.add(path.name)
            name = path.relative_to(ROOT).as_posix()
            files[name] = digest(path)
            if path.suffix in {'.mp4','.png'}:
                continue
            data = path.read_bytes()
            text = data.decode('utf8')
            need(b'\0' not in data and b'\r' not in data and not text.startswith('\ufeff'),
                 'noncanonical text: '+name)
            need(not re.search(r'(?i)(?:[a-z]:[\\/]users[\\/]|/[h]ome/[^/\s]+/|'
                               r'gh[pors]_[a-z0-9]{28,}|github_pat_[a-z0-9_]{30,}|'
                               r'-----BEGIN (?:RSA |EC )?PRIVATE KEY-----)',text),
                 'sensitive pattern: '+name)
            if path.suffix=='.md':
                for target in re.findall(r'\]\(([^)#]+)', text):
                    if target.startswith('https://'):
                        continue
                    link = (folder/target).resolve()
                    need(link.is_relative_to(ROOT) and (link.is_file() or (writing and link==LIST)),'missing link: '+target)
        need(present == expected,'missing: '+str(expected-present))
    return ''.join(f'{s}  {p}\n' for p,s in sorted(files.items())).encode('utf8')


def seals(data):
    for record in data.values():
        for code in (record.get('code',{}),record.get('config',{}).get('code',{})
                     if isinstance(record.get('config'),dict) else {}):
            for k, s in code.items():
                need(k in CODE and digest(SRC/k)==s, 'recipe: '+k)
    source = data['sources']
    rows = source['split']
    need(source['base'] == BASE == data['diagnosis']['base'],'base branch')
    need(not any(source['repeated_'+k] for k in ('bytes','frames','pixels')), 'split overlap')
    need(sum(r['frames'] for r in rows.values()) == source['digests_checked_per_field']
         == data['audit']['counters']['frames'] == 10192, 'source frame count')
    need(all(sum(v['by_camera'].values())==v['frames'] and not v.get('not_adjacent',0)
             for v in rows.values()),'split')
    for tag in ('train','extra'):
        baseline = data['base-'+tag]
        need(baseline['stage'] == tag and baseline['sources'] == ref('sources')
             and baseline['images']==rows[tag]['frames'],'base '+tag)
    need(data['warm']['equal'] and data['warm']['checked']==1, 'startup check')
    p,s = data['fit-P'],data['fit-S']
    for key in ('sampled','parameters','training','epochs','steps','batch','seed'):
        need(p[key]==s[key], 'training controls')
    need(p['training']['source']==ref('base-train') and p['seed']==173761 and p['weights']!=s['weights']
         and len(p['sampled'])==p['epochs']==10,'training seals')
    t = p['training']['counts']
    need(t['pairs']+t['skipped']==rows['train']['pairs'] and
         t['positive_questions']<=t['questions']<=t['n'] and
         t['positive_questions']<=t['positive']<=t['n'],'training labels')
    for key in ('dev','test','x','extra'):
        seal, cost = data[key+'-seal'], data[key+'-cost']
        pack = rows[key]
        setup = seal['config']
        need(setup['stage']==key and setup['split']==ref('sources') and
             seal['pairs']==pack['pairs']==cost['calls']==cost['pairs'] and
             cost['seal']==ref(key+'-seal') and pack['frames']==seal['frames'], 'prediction seal')
        need(setup['models']=={k:ref('fit-'+k) for k in ('P','S')}, 'reader')
        need(setup['detector']==(ref('base-extra') if key=='extra' else
             digest(PRIOR/(key+'-seal.json'))), 'I packets')
        if key != 'dev':
            need(setup['dev']==ref('calibration'), 'development seal')
    cal = data['calibration']
    need(cal['seal']==ref('dev-seal') and cal['valid']+cal['skipped']==rows['dev']['pairs']
         and cal['gt']==28==cal['total']['gt'] and cal['cut']==data['counts']['cut'], 'dev tally')
    for arm, grid in cal['grid'].items():
        need(len(grid)==19,'calibration grid')
        for i,v in enumerate(grid,1):
            need(v['cut']==i/20 and v['f']==5*v['hit']/(cal['gt']+4*v['pred']), 'F0.5')
        win = max(grid,key=lambda v:(v['f'],v['cut']))
        need(win['cut']==cal['cut'][arm] and
             all(win[k]==cal['total'][arm+'_'+k] for k in ('hit','pred')),'selection')
    need(data['diagnosis']['seal']==digest(PRIOR/'test-seal.json'), 'prior test')
    for key in ('x','extra'):
        need(data['counts']['private'][key]['pred']==ref(key+'-seal'),'scoring')
    h = data['H-seal']
    cache = json.loads((ROOT/'reports/vehicle-masks/lock.json').read_bytes())['public']
    need(h['source']==digest(ROOT/'reveal_detector/network.py') and cache==h['vm'] and
         sum(h['usage'].values())==h['images']==rows['x']['frames']+rows['extra']['frames'],
         'H source')
    need(data['witness']['seal']==ref('H-seal') and data['witness']['counts']==ref('counts'),
         'witness proof')
    tr = data['transfer-seal']
    need(tr['diagnosis']==ref('diagnosis') and tr['discovery']==ref('witness') and
         tr['predictions']==ref('test-seal') and tr['weights']==h['weights'] and
         tr['computed']+tr['reused']==rows['test']['frames'] and
         data['transfer']['seal']==ref('transfer-seal'), 'transfer proof')
    log = data['audit']
    c = log['counters']
    need(not log['differences'] and log['proofs']=={n:ref(n) for n in
         ('diagnosis','counts','witness','transfer')}, 'audit references')
    need(c['input_pairs']==c['valid_pairs']+c['excluded']==sum(rows[k]['pairs']
         for k in ('test','x','extra')) and c['labels']==476680,'audit totals')
    app = data['adapter']
    v = app['stats']
    need(app['config']==ref('x-seal') and app['synthetic'] and app['mismatch']==0 and
         v['pairs']==22 and v['observed']==v['held']+v['geometric']+v['unknown'], 'advisory adapter')

def add(total, rows):
    rows = list(rows)
    need(set(total)==set().union(*(set(r) for r in rows)),'counter keys')
    for field,num in total.items():
        need(type(num)==int and num>=0 and num==sum(v.get(field,0) for v in rows), 'sum: '+field)


def diagnose(d):
    for entry in [d['total'],*d['groups'].values(),*d['cameras'].values()]:
        a,m = entry['all'],entry['main']
        need(m['correct']==a['hit'] and m['proposed']==m['correct']+m['different']+m['unresolved'],
             'link proposals')
        for pair in [('small','regular'),('near','isolated')]:
            add(a,(entry[key] for key in pair))
        for key,v in entry.items():
            if key=='main':
                continue
            need(v['same']==v['both']+v['old_only']+v['now_only']+v['neither'],'eligibility')
            need(v['both']==v['hit']+v['broken']+v['wrong']+v['unknown'],'paired endpoints')
            need(v['no_box']+v['low_overlap']+v['conflict']==v['old_only']+v['now_only']
                 +2*v['neither'],'missed endpoints')
            for op in ('old','now'):
                need(v[op+'_covered']<=v[op+'_free']<=v[op+'_only'],'anchor')
    for key,row in d['total'].items():
        add(row,(x[key] for x in d['groups'].values()))
        add(row,(x[key] for x in d['cameras'].values()))
    a = d['total']['all']
    need(d['prioritize_endpoints'] == (2*(a['same']-a['both']) >= a['same']-a['hit']),
         'diagnostic decision')


def validate_row(r, arms):
    need(all(type(n)==int and n>=0 for n in r.values()), 'negative/noninteger count')
    for name in arms:
        def val(k):
            return r[name+'_'+k]
        need(val('pred')==sum(val(k) for k in
             ('hit','bad_anchor','changed','outside','misplaced','redundant')), 'recovery breakdown')
        need(val('hit')<=r.get('reachable',r['gt'])<=r['gt'] and
             val('pred')<=r.get('ask',val('pred')),'support ceiling')
        if name+'_old' in r:
            need(val('hit')==val('old')+val('now'), 'support direction')
        for sub in ('small','reveal','near','old','now'):
            if name+'_'+sub in r:
                need(val(sub)<=min(r[sub],val('hit')),'subgroup')
        for op in OPS:
            need(val(op+'_hit') <= min(val(op+'_pred'),r[op+'_gt']),'event bounds')
            if 'B_'+op+'_hit' in r:
                need(0 <= r['B_'+op+'_hit']-val(op+'_hit') <= r['B_'+op+'_pred']-val(op+'_pred'),
                     'withholding')
        if name+'_history_pred' in r:
            need(val('history_hit')<=r['history_gt'] and val('history_pred')==
                 sum(val('history_'+v) for v in ('hit','bad','other','stale')), 'history')
        if name+'_remote' in r:
            need(val('bad_anchor')==val('remote')+val('imprecise')+val('conflict'),'witness')


def transfer_ci(days):
    """Independent implementation: day multiplicity matrix instead of indexing each field."""
    import numpy as np
    size = len(days)
    draws = np.random.default_rng(173761).integers(0, size, size=(20000,size))
    matrix = np.zeros((len(draws),size),dtype=np.int64)
    np.add.at(matrix,(np.arange(len(draws))[:,None],draws),1)
    def get(k):
        return matrix @ np.asarray([r.get(k,0) for r in days],np.int64)
    def f(arm):
        n = get('gt') + get(arm+'_pred')
        return np.divide(2.*get(arm+'_hit'),n,out=np.full(len(draws),np.nan),where=n>0)
    ref_f = f('L')
    result = {}
    for other in ('P','H','W'):
        delta = ref_f - f(other)
        finite = delta[np.isfinite(delta)]
        low,high = np.percentile(finite,[2.5,97.5])
        result[other] = dict(low=float(low),high=float(high),n=len(finite))
    return result


def study(data, math_check):
    d, c, r = data['diagnosis'],data['counts'],data['results']
    h, t = data['witness'],data['transfer']
    diagnose(d)
    validate_row(data['calibration']['total'],METHODS)
    need(r==stats_le.statistics(c,None if math_check else r['ci']),'unmatched primary methods')
    need(not r['gate']['A'] and r['gate']['B'] and not r['gate']['detail_A']['precision'],
         'incorrect headline')
    for group,rows in c['total'].items():
        cams = c['cameras'][group]
        add(rows, cams.values())
        add(rows, c['blocks'][group])
        for v in [rows,*cams.values(),*c['blocks'][group]]:
            validate_row(v,METHODS)
            need(v['K_hit']==v['reachable'] and v['K_pred']==v['ask']
                 and v['K_history_hit']==v['history_reachable'], 'all-keep control')
        other = h['rows'][group]
        # Per-camera witness deltas omit zero error subtypes and unchanged eligibility counts.
        shared=('pairs','gt','in_gt','out_gt','near','small')
        witness_rows={}
        need(cams.keys()==h['cameras'][group].keys(),'camera keys')
        for name, measured in h['cameras'][group].items():
            need(measured.keys() <= other.keys(),'extra witness fields')
            witness_rows[name]={k:(cams[name][k] if k in shared else measured.get(k,0)) for k in other}
        add(other,witness_rows.values())
        for k,v in [('all',other),*witness_rows.items()]:
            validate_row(v,('P','A','D','J','H'))
            origin = rows if k=='all' else cams[k]
            need(all(n==origin[key] for key,n in v.items() if key in origin), 'witness source')
            for item in ('hit','pred'):
                need(v['J_'+item]<=min(v['A_'+item],v['D_'+item]) and
                     v['D_'+item]<=v['H_'+item], 'set intersection')
    need(sum(v['pairs']+v['skip'] for v in c['total'].values())==1930,'evaluation sample')
    for group, row in t['total'].items():
        a = d['groups'][group]['all']
        need(row['same']==a['same'] and row['gt']==a['old_free']+a['now_free'] and
             row['existing']==a['hit'],'transfer opportunities')
        cam_rows = [v for k,v in t['cameras'].items() if k==group or
                    (group=='cnr' and k.startswith('cnr-'))]
        add(row,cam_rows)
        add(row,t['blocks'][group])
        for v in [row,*cam_rows,*t['blocks'][group]]:
            if v.get('pairs'):
                validate_row(v,('B','P','H','W','L'))
                for field in ('hit','pred'):
                    need(v['H_'+field]<=v['L_'+field]<=v['W_'+field] and
                         v['P_'+field]<=v['W_'+field], 'transfer subset')
        ci=t['ci'][group]
        if math_check:
            need(transfer_ci(t['blocks'][group])==ci,'transfer resampling')
        if group in ('cnr','ufpr05'):
            p = stats_le.values(row,'L')
            conditions={'precision':p['precision']>=.70}
            for name in ('P','H'):
                conditions['gain_'+name]=p['f1']-stats_le.values(row,name)['f1']>=.01
                conditions['positive_'+name]=ci[name]['low']>0
            for op in OPS:
                conditions['retained_'+op]=100*(row['B_'+op+'_hit']-row['L_'+op+'_hit'])<=row[op+'_gt']
            need(conditions==t['gate']['checks'][group],'transfer criteria')
    passed=all(all(check.values()) for check in t['gate']['checks'].values())
    need(not passed and passed==t['gate']['passed'],'transfer outcome')
    danger=data['risk']
    for key,subset,base,n in [('cameras',danger['cameras'],c['cameras']['X'],6),
                               ('blocks',danger['blocks'],c['blocks']['X'],4)]:
        rows = subset.values() if key=='cameras' else subset
        original = base.values() if key=='cameras' else base
        for record,values in zip(rows,original,strict=True):
            for event in OPS:
                chan=record[event]
                dif=stats_le.differences(values,event)
                need(chan['lost']==dif['lost'] and chan['loss']==dif['recall_loss'] and
                     chan['over_limit']==(chan['loss']>.01),'risk arithmetic')
        need(sum(any(rec[k]['over_limit'] for k in OPS) for rec in rows)==n,'risk groups')
    if math_check:
        need(risk(c)==danger,'risk resampling')


def displays(data):
    h=(REPORT/'index.html').read_bytes()
    need(h==cards_le.build() and b'connect-src \'none\'' in h and b'https://' not in h
         and b'http://' not in h, 'self-contained page')
    need(tables_le.make().encode('utf8')==(REPORT/'tables.md').read_bytes(),'generated tables')
    s=data['screen']
    states=[len(row['options']) for row in cards_le.make()]
    need(states==s['choices'] and s['states']==sum(states)*len(s['sizes'])==162 and
         s['errors']==s['network']==0 and s['slider'] and s['keyboard'], 'layout')
    need(all(0<=i<len(states) and 0<=j<states[i] and length>0
             for i,j,length in exhibit.STORY), 'cut list')
    seconds=exhibit.SECONDS
    need(s['video']==dict(seconds=seconds,fps=30,frames=seconds*30,cuts=len(exhibit.STORY),
         width=1600,height=900,audio=False,codec='h264'), 'video metadata')
    buf=(REPORT/'LE01.png').read_bytes()
    need(buf.startswith(b'\x89PNG\r\n\x1a\n') and
         [int.from_bytes(buf[j:j+4],'big') for j in (16,20)]==[1600,900], 'poster')
    with (REPORT/'LE01.mp4').open('rb') as f:
        need(f.read(8)[4:]==b'ftyp','film')


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--math',action='store_true',help='repeat paired resampling with NumPy')
    cli.add_argument('--write',action='store_true',help='author only: make checksum file')
    args=cli.parse_args()
    need(__debug__,'do not use -O')
    listing=inventory(args.write)
    if not args.write:
        need(LIST.read_bytes()==listing,'file manifest differs')
    data={k:valid_json((REPORT/(k+'.json')).read_bytes()) for k in AGG}
    seals(data)
    study(data,args.math)
    displays(data)
    if args.write:
        LIST.write_bytes(listing)
    print('OK',len(listing.splitlines()),'checksums;',len(data),'aggregate files; recovery=fail,',
          'change=pass, transfer=fail; date resampling', 'rechecked' if args.math else 'not repeated')


if __name__=='__main__':
    main()
