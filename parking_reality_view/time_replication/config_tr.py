"""Stage definitions, provenance, local storage. No detector or scoring imports."""
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'reports'/'time-replication'
DW=ROOT/'dual_witness'
sys.path.append(str(DW))
from config_dw import (store, sources, save_distinct, need, offline, digest, read, write,
                       SPLIT as OLD, pins as dw_pins, upstream, name, get as prior)

BASE='486e25163190ca451ee780c34b6c0c8a2d8527b9'
SPLIT={'dev':OLD['dev'],'june':OLD['test'],'test':(13,15,17,18,19,20,23,24,25,27,28,29)}
LAYOUTS=(0,1)
# i, j, exchange B's windows, change in B clock after window one
EDGES=((0,1,0,0),(1,2,0,0),(0,2,0,0),(0,1,1,0),(1,2,1,0))+tuple(
       (i,i+1,0,step) for step in (-6,6,-3,3) for i in (0,1))
GROUPS=('near','apart','swap','jump','small')
KIND=('near','near','apart','swap','swap','jump','jump','jump','jump',
      'small','small','small','small')
MODES=('W','P','H','R')


def get(key):
    return read(OUT/(key+'.json'))


def pins():
    paths=[HERE/p for p in ('config_tr.py','phase.py','predict_tr.py','score_tr.py',
                             'summary_tr.py','audit_tr.py','PROTOCOL_ko.md','FREEZE_ko.md')]
    return {**dw_pins(),**{p.relative_to(ROOT).as_posix():digest(p) for p in paths}}


def private(sn,k):
    return store()/f'tr-{sn:02d}-{k}.npz'


def validate_repeat(stage,scenes):
    if stage=='test':
        need(not set(SPLIT[stage]).intersection(sum(OLD.values(),())),'evaluation overlap')
        return
    old=prior(('dev' if stage=='dev' else 'test')+'-seal')['scenes']
    for sn,data in scenes.items():
        need(data['inputs']==old[sn]['inputs'],'repeat input')
        for k,z in data['rigs'].items():
            need(all(z[n]==old[sn]['rigs'][k][n] for n in ('centres','outlines','observed')),
                 'repeat acquisition')


def run_cli(func):
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='+',choices=SPLIT)
    sys.addaudithook(offline)
    for stage in p.parse_args().stage:
        func(stage)
