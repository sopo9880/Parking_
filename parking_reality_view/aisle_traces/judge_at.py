"""Frozen AT01 decision logic, no dependency on sensor code or third party packages."""
from config_at import SCENES, VIEWS, METHODS, OPTIONS, KINDS, TIMES, key


def ratio(a,b):
    return a/b if b else None


def tally(cases):
    rows=list(cases)
    def add(values):
        return {k:sum(a[k] for a in values) for k in values[0]}
    g=add([r['scope'] for r in rows])
    routes={}
    for m in METHODS:
        q=add([r['routes'][m] for r in rows])
        q.update(coverage=ratio(q['road'],g['road']),intrusion=ratio(q['cell'],g['cell']),
                 empty_rate=ratio(q['empty'],g['empty']))
        routes[m]=q
    pos={}
    for m in OPTIONS:
        q=add([r['positions'][m] for r in rows])
        q.update(f1=ratio(2*q['hit'],q['pred']+g['target']),recall=ratio(q['hit'],g['target']),
                 lane_rate=ratio(q['lane'],q['pred']))
        pos[m]=q
    return dict(scope=g,routes=routes,positions=pos)


def fold(rows,ids,views,k='base',sec=120):
    return tally(rows[str(i)][j][key(k,sec)] for i in ids for j in views)


def summarize(rows,stage):
    ids=SCENES[stage]
    views=VIEWS[stage]
    all_cases={key(k,sec):fold(rows,ids,views,k,sec) for k in KINDS for sec in TIMES}
    single={j:fold(rows,ids,j) for j in views}
    leave={}
    for sn in ids:
        rest=[i for i in ids if i!=sn]
        r=fold(rows,rest,views)['routes']
        p=fold(rows,rest,views,'clean')['positions']
        leave[str(sn)]=dict(road_delta=r['T']['coverage']-r['J']['coverage'],
                   lane_reduction=p['V']['lane']-p['H']['lane'])
    ref=all_cases[key('base',120)]['routes']
    k,t,j=ref['K'],ref['T'],ref['J']
    g=all_cases[key('base',120)]['scope']
    main=dict(through=5*t['road']>=2*g['road'],capture=k['road']>0 and 4*t['road']>=3*k['road'],
              protected=100*t['cell']<=g['cell'],
              untouched=g['empty']>0 and 50*t['empty']<=g['empty'],
              half=k['cell']>0 and 2*t['cell']<=k['cell'],
              placebo=20*(t['road']-j['road'])>=3*g['road'],
              views=all(z['routes']['T']['road']>z['routes']['J']['road'] for z in single.values()),
              drop_one=all(x['road_delta']>0 for x in leave.values()))
    p=all_cases[key('clean',120)]['positions']
    h,v=p['H'],p['V']
    secondary=dict(lane=v['lane']>0 and 2*h['lane']<=v['lane'],
                   preserve=v['hit']>0 and 100*h['hit']>=98*v['hit'],
                   drop_one=all(x['lane_reduction']>0 for x in leave.values()))
    return dict(pooled=all_cases,views=single,leave=leave,
                main=main if stage=='test' else None,secondary=secondary if stage=='repeat' else None,
                decision=(all(main.values()) if stage=='test' else all(secondary.values()) if stage=='repeat' else None))
