from pathlib import Path
import os,sys,json
P=Path(__file__).resolve().parent;R=P.parent;sys.path[:0]=[str(R/'exposed_pavement'),str(R/'external_vacancy_check'),str(R/'bay_anchor')];import ep_io as e
import numpy as np
from data import unpack
D=Path(os.environ['LOCALAPPDATA'])/'ParkingObstructionProbeVOP01';O=R/'reports/obstruction-probe';sha=e.sha;dump=e.dump
def inputs():
 old,ix=e.source();f=e.D/'frozen.json';assert sha(f)=='0fba20a4358e20c44383e601f82977b5de383b8874bb75011ab6d94fb8b67ecc';return old,ix,json.loads(f.read_bytes())['sites']
def record(idx):
 f=e.vb.OUT/'records'/f'{idx:04d}.json';return json.loads(f.read_bytes())

