from pathlib import Path
import hashlib,os,json
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/external-vacancy-check'
C=Path(os.environ['LOCALAPPDATA'])/'ParkingExternalVacancyEVC01'
def dump(p,z):p.write_bytes((json.dumps(z,separators=(',',':'),sort_keys=True)+'\n').encode())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

