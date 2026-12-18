import json,hashlib,os,sys
from pathlib import Path
P=Path(__file__).resolve().parent;O=P.parent/'reports/vacancy-appearance-proof'
C=Path(os.environ['LOCALAPPDATA'])/'ParkingVacancyAppearanceVEP01'
PBO=Path(os.environ['LOCALAPPDATA'])/'ParkingPeerBlackoutPBO01'/'frozen.json'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):p.write_bytes((json.dumps(d,ensure_ascii=False,separators=(',',':'),sort_keys=True)+'\n').encode())
def ancestors():
    sys.path.insert(0,str(P.parent/'peer_blackout'));sys.path.insert(0,str(P.parent/'anchor_transfer'));sys.path.insert(0,str(P.parent/'clock_geometry'))
def prior():
    assert sha(PBO)=='6d0d911b1551aee4d3643423689483f953e8e1c7c51a5f6b49aba3d104814e64';return json.loads(PBO.read_bytes())

