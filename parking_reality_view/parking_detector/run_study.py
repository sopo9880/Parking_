"""Local, resumable phase runner. Use release only on anonymous aggregate exports."""
from pathlib import Path
import subprocess
import sys
import argparse

from settings_local import STORE,METHODS
HERE=Path(__file__).resolve().parent


def call(*args):
    print('RUN',*args,flush=True)
    subprocess.run([sys.executable,*args],cwd=HERE,check=True)


def run(stage):
    if stage=='inputs':
        call('pklot.py')
        for source in ['public','site']:
            call('capture.py',source)
    if stage=='train':
        for m in ['D','E','F']:
            call('adapt.py',m)
    if stage=='predict':
        for m in METHODS:
            call('direct.py',m)
        call('head_control.py')
        for m in ['A','D','E','F']:
            if not (STORE/('low-'+m+'-seal.json')).exists():
                call('quality.py',m)
        call('freeze.py')
    if stage=='grade':
        if not (STORE/'observations-seal.json').exists():
            raise ValueError('Must freeze all arms first')
        for name in ['detector_score','transfer_score','retention','evidence','recount']:
            call(name+'.py')
    if stage=='scale':
        for m in ('G','H','I'):
            call('adapt_scale.py',m)
        for m in ('G','H','I','A','B_NMS','E','F'):
            call('scale_predict.py',m)
        call('scale_freeze.py')
    if stage=='temporal':
        for m in ['A','B_NMS','I','seal']:
            call('temporal.py',m)
    if stage=='release':
        call('aggregate.py')
        call('scale_score.py')
        call('mechanism.py')
        call('map_audit.py')
        call('public_conditions.py')
        call('temporal_score.py')
        call('build_page.py')


if __name__=='__main__':
    choices=['inputs','train','predict','grade','scale','temporal']
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=choices+['all','release'])
    arg=parser.parse_args()
    for phase in (choices if arg.stage=='all' else [arg.stage]):
        run(phase)
