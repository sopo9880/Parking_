from pathlib import Path
import os,sys,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT/'count_bands'))
from cbi_io import public,SOURCE,put,sha,canon
from bands import scales
STORE=Path(os.environ.get('QRC01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingLocalResidualBands20261218'));OUT=ROOT/'reports/local-residual-bands'
def source():
    a=public();cal=[];groups={}
    def counts(r):
        b,x,z=[r[k] for k in ('B_NMS','A','C')];assert b['gt']==x['gt']==z['gt'];return tuple(int(v) for v in (b['pred'],x['pred'],z['pred'],b['gt']))
    for src in ('cnr','pk_camera'):
        for r in a[src]:
            if src=='cnr' and r['unit'] not in ('2','4','6','8'):continue
            cal.append((src+':'+str(r['unit']),*counts(r)))
    for k,v in {'cnr':[r for r in a['cnr'] if r['unit'] not in ('2','4','6','8')],'pklot':a['pk_time'],'epfl':a['epfl_file'],'ndis':a['ndis_all']}.items():groups[k]=[counts(r) for r in v]
    return cal,groups
def field():
    r=json.loads((SOURCE/'field-counts-private.json').read_bytes());v=[r['pred'][k] for k in ('B_NMS','A','C')]+[r['truth']];assert all(len(q)==124 for q in v)
    return [[tuple(int(a[i][j]) for a in v) for j in range(3)] for i in range(30,124)]
def perturb(triple):return tuple(7*i//10 for i in triple)

