from pathlib import Path
from collections import defaultdict,Counter
import os,sys,hashlib,json
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/arrival-echo-ledger';C=Path(os.environ['LOCALAPPDATA'])/'ParkingArrivalEchoECL01'
sys.path.insert(0,str(R/'peer_onset_witness'));from common import TRIOS,links_for,models,refs,dump,sha
F=Path(os.environ['LOCALAPPDATA'])/'ParkingPeerOnsetPON01/frozen.json'
def source():
    assert sha(F)=='77b45b963aa1a72faff99f5162d5bc969b713948a738a3967bd04c8fb61dd29c'
    return json.loads(F.read_bytes())
def graph(m,tri):
    sizes=m['-'.join(map(str,tri))];l,_=links_for(tri,sizes)
    return {tuple(sorted(((c,i),(p,j)))) for c,mp in l.items() for i,items in mp.items() for p,j,_ in items}
