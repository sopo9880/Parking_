"""DW01 storage and audit boundary; accessible for checks without NumPy."""
import os, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'reports'/'dual-witness'
AT=ROOT/'aisle_traces'
sys.path.append(str(AT))
from config_at import (RC, MS, LM, digest, need, store, read, write, name, offline, upstream,
                       cache, inputs, FRESH)

BASE='cbbe716a4a977443ada4537fc2737a4214800396'
SPLIT={'dev':(1,2,10,11),'test':tuple(range(3,10)),'later':(12,14,16,22,26,30)}
GROUPS=('near','apart','replay')
MODES=('G','W','Z')
EDGES=((0,1,False),(1,2,False),(0,2,False),(0,1,True),(1,2,True))
LAYOUTS=(0,1)
STRESS=(2,)


def get(key):
    return read(OUT/(key+'.json'))


def sources(sn):
    if sn not in FRESH:
        return inputs(sn)
    known=upstream()
    dest={}
    for k in ('scene','frames','agents','instances','obstacles'):
        key=name(sn,k)
        p=Path(os.environ['AT_CACHE'])/key
        need(p.stat().st_size==known[key]['bytes'] and digest(p)==known[key]['sha256'],key)
        dest[k]=p
    return dest


def pins():
    direct=['config_dw.py','rig.py','witness.py','predict_dw.py','score_dw.py','summary_dw.py',
            'audit_dw.py','PROTOCOL_ko.md','FREEZE_ko.md']
    paths=[HERE/k for k in direct]
    paths+=[AT/'config_at.py',MS/'sources.py',MS/'corpus.py',MS/'motion.py',
            RC/'settings.py',RC/'predict.py',RC/'rows.py',LM/'metric.py',LM/'scene_lm.py',LM/'data_lm.py']
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def private(sn,k):
    return store()/f'dw-{sn:02d}-{k}.npz'


def save_distinct(file,data):
    if file.exists():
        need(read(file)==data,('existing results differ',file.name))
    else:
        write(file,data)
