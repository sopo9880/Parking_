from pathlib import Path
import os,json,hashlib
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
HOME=Path(os.environ['LOCALAPPDATA']); STORE=HOME/'ParkingDetectorQuality'
WORK=HOME/'ParkingTriwindowWitnessTWW01'; REPORT=ROOT/'reports/triwindow-witness'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def check(p,d):
    if sha(p)!=d:raise ValueError('Integrity check failed: '+p.name)
    return p
def write(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n',encoding='utf-8',newline='\n')
def locked(area,file,seal):
    s=read(area/seal);return read(check(area/file,s['outputs'][file]))
def checked_pred():
    doc=read(WORK/'sealed.json')
    return read(check(WORK/'predictions.json',doc['sha256']))

