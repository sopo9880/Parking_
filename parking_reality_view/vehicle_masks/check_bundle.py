"""VM01 aggregate release verifier. Core checks use only Python 3.11+ stdlib."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import render

SRC = Path(__file__).resolve().parent
REPORT = SRC.parent/'reports/vehicle-masks'
INDEX = REPORT/'sha256sums.txt'
ARTS = set('''.gitattributes README.md inventory.md validation.md journal.md metrics.json
    audit.json diagnostics.json runtime.json screen.json lock.json public-fingerprints.json VM01.png VM01.mp4 index.html'''.split())
CODE = set('''.gitattributes PROTOCOL_ko.md MEASUREMENT_ko.md DIAGNOSTICS_ko.md README.md
    data.py inference.py run.py geometry.py aggregate.py registry.py score.py audit.py
    public_replay.py fingerprints.py single.py link.py diagnostics.py test_vm01.py test_diagnostics.py
    render.py viewer.template check_bundle.py inspect_local.html test_view.py'''.split())
ARMS = 'RVYHSFNZCG'
checks = 0


def need(ok, note):
    global checks
    checks += 1
    if not ok:
        raise ValueError(note)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def get(k):
    return json.loads((REPORT/(k+'.json')).read_bytes())


def validate_counts(row):
    x = row
    need(all(type(v) == int and v >= 0 for v in x.values()), 'nonnegative count')
    need(x['tp75'] <= x['tp50'] <= min(x['gt'], x['pred']-x['blank']), 'mask correspondence')
    need(x['pair75'] <= x['pairs'] and x['small75'] <= min(x['small'],x['tp75']), 'subsets')
    need(x['fixed75'] <= min(x['anchors'], x['tp75']) and x['anchors'] <= min(x['gt'],x['pred']), 'anchors')
    need(x['fixed_iou_1e6'] <= x['anchors']*1000000, 'fixed IoU')
    need(x['leak5'] <= x['directed'] and x['directed']+x['directed_blank'] <= 2*x['pairs'], 'neighbors')


def same_keys(g, arms):
    for k in ['gt','pairs','images','small']:
        need(len({g[a][k] for a in arms}) == 1, 'common GT '+k)
    for k in ['pred','anchors']:
        need(len({g[a][k] for a in 'RYSFNZCG'}) == 1, 'same Y inputs '+k)


def merge(rows):
    out = Counter()
    for r in rows:
        out.update(r)
    return out


def audit_counts(metrics, diag, math_check=False):
    groups = metrics['groups']
    for key, methods in groups.items():
        need(set(methods)==set(ARMS), key+' methods')
        same_keys(methods, ARMS)
        for m in methods:
            validate_counts(methods[m])
    expected = dict(cnr=(1420,1407,8),ndis=(142,142,7),pk_camera=(256,256,None))
    ok1, ok2 = True, True
    for ds, (total,n,blocks) in expected.items():
        g = groups[ds]
        inp = metrics['inputs'][ds]
        need(inp['images']==total and inp['labeled']==n and inp['skipped']==total-n, 'support')
        need(g['Y']['images']==n and inp['proposals']>=g['Y']['pred'], 'eligible estimates')
        need(max(inp['negative'],inp['zoom'])<=inp['proposals'], 'prompt counts')
        if ds!='pk_camera':
            cond = ['ndis_day','ndis_night'] if ds=='ndis' else ['cnr_cam'+str(i) for i in range(1,10)]
            for m in ARMS:
                need(merge(groups[k][m] for k in cond) == Counter(g[m]), 'condition totals')
        if ds!='ndis':
            f=groups[ds+'_full']
            for m in ARMS:
                need(f[m]['images']==n and f[m]['pred']<=g[m]['pred'] and f[m]['gt']<=g[m]['gt'], 'window')
        b = metrics['blocks'][ds]
        ci = metrics['uncertainty'][ds]
        need((blocks is None or len(b)==blocks) and len(b)==ci['blocks'], 'clusters')
        for m in ['Y','C']:
            need(merge(group[m] for group in b) == Counter(g[m]), 'block sums')
        need(ci['seed']==33157 and ci['draws']==20000, 'resampling')
        for k in ['f75','f50','pair']:
            lo, hi = ci[k]['interval']
            need(-1 <= lo <= hi <= 1 and 0 <= ci[k]['positive']<=ci[k]['usable']<=20000,'interval')
        if math_check:
            from aggregate import resample
            fresh=resample({str(i).zfill(4):v for i,v in enumerate(b)})
            need(fresh==ci, 'resampling values')
        y,c=g['Y'],g['C']
        comp = metrics['comparisons'][ds]
        for code in ['SF','FN','NC','SZ','ZC','YC','YS','YG']:
            a = comp[code]
            need(a['gained']+a['lost']<=a['n']<=y['anchors'], 'fixed transitions')
            if code in ['SF','YC','YS','YG']:
                left,right = g[code[0]], g[code[1]]
                need(a['n']==left['anchors'] and a['gained']-a['lost']==right['fixed75']-left['fixed75'],
                     'changes in fixed IoU crossings')
                need((a['before_1e6'],a['after_1e6'])==(left['fixed_iou_1e6'],right['fixed_iou_1e6']),
                     'fixed IoU totals')
        for prompt,pair in [('positive','SF'),('negative','FN')]:
            role=diag['points'][ds][prompt]
            need(set(role) <= {'own','other','both','unmarked','outside'}, 'point categories')
            need(merge(role.values())==Counter(comp[pair]),'point vs mask changes')
        v = comp['redistribution']
        need(c['tp75']-y['tp75']==v['new']-v['lost'], 'assignment redistribution')
        need(c['pair75']-y['pair75']==v['pairs_new']-v['pairs_lost'], 'pair redistribution')
        if ds=='pk_camera':
            continue
        delta = {m: 2*(c['tp'+m[1:]]-y['tp'+m[1:]])/(y['gt']+y['pred']) for m in ['f75','f50']}
        delta['pair'] = (c['pair75']-y['pair75'])/y['pairs']
        test=metrics['gate']['tests'][ds]
        for m, v in delta.items():
            need(math.isclose(test['delta'][m],v,abs_tol=1e-14), 'decision differences')
        cond=dict(f75=delta['f75']>=.02, f50=delta['f50']>=-.01, lower=ci['f75']['interval'][0]>0,
                  pair=delta['pair']>=.02)
        need(all(cond[k]==test[k] for k in cond), 'decision tests')
        ok1 &= cond['f75'] and cond['f50'] and cond['lower']
        ok2 &= cond['pair']
    need(metrics['gate']['contour']==ok1 and metrics['gate']['separation']==ok2, 'decision result')
    need(groups['ndis_day']['Y']['images']==112 and groups['ndis_night']['Y']['images']==30, 'day / night')
    q = diag['links']
    need(q['windows']+q['no_annotation_window']==diag['receipt']['n'], 'adjacent images')
    for m in 'BYC':
        need(q[m+'_right']+q[m+'_wrong']+q[m+'_unknown']==q[m+'_proposed'], 'known + unknown')
        need(q[m+'_right']<=q['opportunities']<=q['truth'],'identity opportunities')
    field=metrics['field']
    need(merge(field[k] for k in ['TL','BL','BR'])==Counter(field['all']), 'field totals')
    for k,row in field.items():
        need(row['images']==(498 if k=='all' else 166), 'development panel count')
        need(row['agree75']+row['discord50']<=row['proposals'], 'agreement categories')
        need(max(row['touch10_Y'],row['touch10_C'])<=row['near'], 'observable overlap')
    for ds,n in [('cnr',1420),('ndis',142),('pk_camera',256),('site',498)]:
        row=metrics['timing'][ds]
        need(row['n']==n and all(0<=a<=b for a,b in row['ms_p50_p95'].values()), 'timings')


def audit_receipts():
    metrics, diag, verified, speed, lock = map(get,['metrics','diagnostics','audit','runtime','lock'])
    provenance = metrics['provenance']
    stable = get('public-fingerprints')
    need(stable['frames']==1818 and stable['inputs']==provenance['public_pixels'],'public support')
    need(stable['code']==digest(SRC/'fingerprints.py') and set(stable['methods'])==set(ARMS),'digest methods')
    need(all(re.fullmatch('[a-f0-9]{64}',v) for v in stable['methods'].values()),'public digests')
    for group in ['inference','evaluation']:
        for file,sealed in provenance[group].items():
            need(file in CODE and digest(SRC/file)==sealed, 'changed code '+file)
    need(digest(REPORT/'lock.json')==provenance['predictions']==speed['source'], 'prediction seal')
    need(lock['site']['n']==498 and lock['public']['n']==1818, 'sealed observations')
    need(lock['site']['plan']==lock['public']['plan']==diag['receipt']['plan'], 'plan digest')
    need(verified['metrics']==diag['metrics']==digest(REPORT/'metrics.json'),'raw check provenance')
    for key,script in [(verified['script'],'audit.py'),(diag['code'],'diagnostics.py'),
                       (diag['receipt']['code'],'link.py'),(speed['cli'],'single.py')]:
        need(digest(SRC/script) == key, script+' digest')
    a=verified['checks']
    need(verified['mismatches']==0 and a['panels']==498 and a['missing']==13, 'audit result')
    need(a['images_stats']==1805 and a['images_full']==1663, 'public audit')
    need(a['tables']==(1805+1663)*10 and a['bipartite']==3*a['tables'], 'maximum matchings')
    for m,s in speed['results'].items():
        need(m in 'YHC' and s['n']==24 and 0<=s['below_500_ms']<=24 and
             0<s['p50_ms']<=s['p95_ms'] and s['parity']['panels']==72, 'latency')
    need((REPORT/'index.html').read_bytes()==render.article().encode(), 'demo data binding')
    screen=get('screen')
    need(screen['states']==len(render.DIMS)*sum(render.STATES) and screen['external_requests']==0
         and screen['errors']==0,'offline QA')
    need(screen['video']['seconds']==render.SECONDS and screen['video']['frames']==render.SECONDS*24, 'video')
    return metrics,diag


def manifest():
    rows = []
    for directory, prefix, allowed in [(SRC,'../../vehicle_masks/',CODE),(REPORT,'',ARTS)]:
        actual = {f.name for f in directory.iterdir() if f!=INDEX and f.name!='__pycache__'}
        need(actual==allowed,'Unexpected or missing file: '+str(actual^allowed))
        for name in sorted(actual):
            path=directory/name
            need(path.is_file() and not path.is_symlink(), 'non-regular file')
            if path.suffix not in ('.mp4','.png'):
                b = path.read_bytes()
                need(b'\r' not in b and b'\0' not in b, name+' text')
                body = b.decode('utf8')
                need(not re.search(r'(?i)[a-z]:[\\/]users[\\/]|gh[pousr]_[a-zA-Z0-9]{20,}|-----[B]EGIN .*PRIVATE KEY',
                                   body),name+' public safety')
                if path.suffix in ('.json','.html'):
                    need(not re.search(r'(?i)"(file_name|image_id|car_id|masks|boxes|segmentation|pixel|pts|review_key)"\s*:',
                                       body),name+' individual fields')
                if path.suffix=='.md':
                    for href in re.findall(r'\]\(([^)]+)\)',body):
                        if not href.startswith('https://'):
                            p=(directory/href.split('#')[0]).resolve()
                            need(p.is_relative_to(SRC.parent.parent) and (p.exists() or p==INDEX), 'broken link '+href)
            rows.append(digest(path)+'  '+prefix+name)
    return ('\n'.join(sorted(rows,key=lambda s:s[66:]))+'\n').encode()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--math',action='store_true',help='Also recompute paired resampling; requires NumPy and OpenCV.')
    parser.add_argument('--write',action='store_true',help='Authoring only. Commit after manual inspection.')
    args=parser.parse_args()
    metrics,diag=audit_receipts()
    audit_counts(metrics,diag,args.math)
    expected=manifest()
    if args.write:
        INDEX.write_bytes(expected)
    need(expected==INDEX.read_bytes(),'SHA-256 list mismatch')
    print('VM01 OK:', checks,'checks,',len(expected.splitlines()),'files; mask gate:',
          metrics['gate']['contour'],'neighbor gate:',metrics['gate']['separation'])


if __name__=='__main__':
    main()
