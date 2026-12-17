"""AT01. No raw sensor inputs in this package. See README for local cache paths."""
import os, sys, re, contextlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RC=ROOT/'row_completion'
OUT=ROOT/'reports'/'aisle-traces'
sys.path.append(str(RC))
from settings import (need, read, write, store, digest, offline, name, manifest, inputs, code_pins,
                      DEV, TEST, MAP_URL, MAP_PIN, MS, LM)

BASE='ad78f188c9edffa96da9b2556bd43fc520777690'
FRESH=tuple(range(3,10))
SCENES={'dev':DEV,'test':FRESH,'repeat':TEST}
VIEWS={'dev':'A','test':'NBC','repeat':'NBC'}
KINDS=('base','clean','bias')
TIMES=(30,120)
METHODS=('K','T','D','J')
OPTIONS=('R','V','K','T','D','J','H')


def get(key):
    return read(OUT/(key+'.json'))


def upstream():
    items=get('inputs')
    dated=read(ROOT/'reports'/'motion-sign'/'dates.json')
    prior=manifest()
    expected={r['file']:r for r in dated['files']}
    need(items['doi']==dated['doi'] and items['source']==dated['source'] and
         items['license']==dated['license']=='CC0-1.0','provenance')
    index={k['file']:k for k in items['files']}
    need(len(index)==len(items['files'])==35 and set(index).isdisjoint(prior),'different inputs')
    need(items['bytes']==sum(v['bytes'] for v in index.values()),'bytes')
    for i in FRESH:
        need(index[name(i,'scene')]==expected[name(i,'scene')] and index[name(i,'scene')]['date']=='2020-06-20','date')
        for k in ('scene','frames','agents','instances','obstacles'):
            v=index[name(i,k)]
            need(v['bytes']>0 and re.fullmatch('[a-f0-9]{32}',v['md5']) and
                 re.fullmatch('[a-f0-9]{64}',v['sha256']),'hashes')
    return {**prior,**index}


def pins():
    paths=[HERE/p for p in ('config_at.py','aisles.py','predict_at.py','measure_at.py','judge_at.py',
                              'PROTOCOL_ko.md')]
    paths.extend([RC/'audit_rc.py',MS/'motion.py'])
    return {**code_pins(),**{p.relative_to(ROOT).as_posix():digest(p) for p in paths}}


def local_inputs(n):
    if n not in FRESH:
        return inputs(n)
    known=upstream()
    paths={}
    for kind in ('scene','frames','agents','instances','obstacles'):
        key=name(n,kind)
        file=store()/'annotations'/key
        need(file.stat().st_size==known[key]['bytes'] and digest(file)==known[key]['sha256'],key)
        paths[kind]=file
    return paths


@contextlib.contextmanager
def cache(folder):
    prev=os.environ['MS_STORE']
    need(folder.name=='annotations' and folder.is_dir(),'annotations cache')
    try:
        os.environ['MS_STORE']=str(folder.parent)
        yield
    finally:
        os.environ['MS_STORE']=prev


def where(n,j):
    return store()/f'pass-{n:02d}-{j}.npz'


def key(k,sec):
    return f'{k}_{sec}'
