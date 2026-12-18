from pathlib import Path
import os,json,hashlib
P=Path(__file__).resolve().parent;O=P.parent/'reports/peer-blackout';L=Path(os.environ['LOCALAPPDATA'])/'ParkingPeerBlackoutPBO01'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True)+'\n').encode())
def get_frames():
    base=Path(os.environ['LOCALAPPDATA'])/'ParkingClockGeometry';file=base/'parking-inference-local.json'
    assert sha(file)==json.loads((base/'parking-seal.json').read_bytes())['output']=='06bd103e0c57c63fa88fd85e891867368af05689c2b49bbb792b6c4c5f35e3f9'
    return json.loads(file.read_bytes())

