from pathlib import Path
import os,sys,json
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'count_bands'))
from cbi_io import SOURCE,put,sha,canon,public
STORE=Path(os.environ.get('FAS01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingAuditSample20261218'));OUT=ROOT/'reports/audit-sampling'
def source(ref=False):
    # Human counts are used only by the separate scoring invocation, not for ranking.
    local=json.loads((SOURCE/'field-counts-private.json').read_bytes());pr=['B_NMS','A','C'];groups={'field':[]}
    assert all(len(local['pred'][j])==124 for j in pr)
    for i in range(30,124):
        if ref:tt=[abs(int(local['pred']['B_NMS'][i][p])-int(local['truth'][i][p])) for p in range(3)];groups['field'].append([sum(tt)/3,int(max(tt)>=2)])
        else:groups['field'].append(sum(max(local['pred'][j][i][p] for j in pr)-min(local['pred'][j][i][p] for j in pr) for p in range(3))/3)
    for r in public()['cnr']:
        if str(r['unit']) not in ('1','3','5','7','9'):continue
        k='cam'+str(r['unit']);v=[r[j]['pred'] for j in pr]
        if ref:y=abs(v[0]-r['B_NMS']['gt']);assert len({r[j]['gt'] for j in pr})==1;e=[y,int(y>=2)]
        else:e=max(v)-min(v)
        groups.setdefault(k,[]).append(e)
    assert len(groups)==6;return groups

