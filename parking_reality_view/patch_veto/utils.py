from pathlib import Path
import os,json,hashlib
HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'reports'/'patch-veto'
HOME=Path(os.environ['LOCALAPPDATA'])
LAB=HOME/'ParkingPatchVetoPVT01'
TWW=HOME/'ParkingTriwindowWitnessTWW01'
STORE=HOME/'ParkingDetectorQuality'
PRIOR='0202b171932fd2897220086bd2abd960c8aaef044b3ffb3ad9e634a2d399d09a'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def checked(p,h):
    if sha(p)!=h:raise ValueError('Integrity mismatch: '+p.name)
    return p
def read(p):return json.loads(p.read_bytes())
def put(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode())
def getpred():
    s=read(LAB/'seal.json')
    return read(checked(LAB/'predictions.json',s['predictions']))
