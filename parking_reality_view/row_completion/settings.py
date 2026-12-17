"""Public constants and local storage, without model or score imports."""
import json, os, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REPORT=ROOT/'reports'/'row-completion'
LM=ROOT/'local_metric'
MS=ROOT/'motion_sign'
sys.path.extend([str(LM), str(MS)])
from sources import digest, name, read, write, store

BASE='b5f4a58762f75b1cba6c2c8a149d658c3fa30cea'
DEV=(1,2,10,11)
AM=tuple(range(12,21))
PM=tuple(range(22,31))
TEST=AM+PM
SCENES={'dev':DEV,'test':TEST}
VIEWS={'dev':'A','test':'NBC'}
METHODS=('M','F','F265','F285','R','V')
KINDS=('base','bias','clean','sparse','half','severe','few')
MAP_PIN='8f83c7ab5565ed209c689e18b72d57d9a8f252d58d34074cabbeb0a28f280a10'
MAP_URL='https://raw.githubusercontent.com/MPC-Berkeley/dlp-dataset/7c58963d897b072abcfe46b39eb8d6ed9f3f3ade/dlp/parking_map.yml'


def need(ok, text):
    if not ok:
        raise ValueError(text)


def offline(event,args):
    if event in ('socket.connect','socket.getaddrinfo'):
        raise PermissionError('offline')


def manifest():
    refs={}
    for ref in ('motion-sign','local-metric'):
        data=read(ROOT/'reports'/ref/'inputs.json')
        for item in data['files']:
            k=item['file']
            need(refs.get(k)==item or k not in refs,'mismatched upstream')
            refs[k]=item
    need(len(refs)==5*len(DEV+TEST),'input count')
    return refs


def inputs(i):
    path=Path(os.environ['LM_CACHE' if i in (15,17,19,24,25,28) else 'MS_CACHE'])
    refs=manifest()
    paths={}
    for kind in ('scene','agents','frames','instances','obstacles'):
        key=name(i,kind)
        file=path/key
        need(file.stat().st_size==refs[key]['bytes'] and digest(file)==refs[key]['sha256'],key)
        paths[kind]=file
    date='2020-06-20' if i in DEV else '2020-08-08'
    need(read(paths['scene'])['timestamp'].startswith(date),'date')
    return paths


def code_pins():
    paths=[HERE/x for x in ('settings.py','rows.py','predict.py','measure_rc.py','decision_rc.py','PROTOCOL_ko.md')]
    paths+=[LM/'scene_lm.py',LM/'metric.py',LM/'data_lm.py',MS/'corpus.py',MS/'sources.py']
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}


def private_file(stage,i,view):
    return store()/f'rc-{stage}-{i:02}-{view}.npz'


def get(key):
    return read(REPORT/(key+'.json'))
