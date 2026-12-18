from pathlib import Path
import os,sys,json
from collections import defaultdict
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path[:0]=[str(ROOT/'shape_axis'),str(ROOT/'bay_heatmap')]
from ax_io import inputs,inventory,group,LAB,put,canonical,sha,infer,data_for,polygon,angle,STORE as AX
from math_bay import grid,label,zone_mask,matches
from axis_field import *
EV=('cam3','cam5','cam7','cam9','ufpr04','pucpr')
VGT=Path(os.environ['LOCALAPPDATA'])/'ParkingVacancyGate20261218';OUT=ROOT/'reports/empty-bay-axis';STORE=Path(os.environ.get('EBA01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingEmptyBayAxis20261218'))
def load(p):return json.loads(p.read_bytes())
def bank(g):return VGT/(g+'.json')
def path(g):return STORE/(g+'.json')
def seal():return sha(b''.join(path(g).read_bytes() for g in EV))
def lookup():
 rows=inventory();mp={r['pixel']:(r['pixel'],i,str(r['key']),0) for i,r in enumerate(rows)}
 for i,r in enumerate(load(LAB/'bridge/images.json')):assert r['pixel'] not in mp;mp[r['pixel']]=(r['pixel'],i,str(r['key']),1)
 return rows,mp
