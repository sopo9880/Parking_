import hashlib,json,os
from pathlib import Path
P=Path(__file__).resolve().parent
OUT=P.parent/'reports/third-location-witness'
C=Path(os.environ['LOCALAPPDATA'])/'ParkingThirdLocationWitnessTWC01'
def dump(p,d):p.write_bytes((json.dumps(d,indent=2,ensure_ascii=False)+'\n').encode())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

