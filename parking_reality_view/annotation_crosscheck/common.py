import os,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/annotation-crosscheck'
C=Path(os.environ['LOCALAPPDATA'])/'ParkingAnnotationCrosscheckOXC01';F=Path(os.environ['LOCALAPPDATA'])/'ParkingExternalVacancyEVC01'/'frozen.json'
def h(b):return hashlib.sha256(b).hexdigest()
def dump(p,v):p.write_bytes((json.dumps(v,sort_keys=True,separators=(',',':'))+'\n').encode())
def previous():
    assert h(F.read_bytes())=='178561f1a126e92b4d088479c510515abe2e46c40fa43d458d791c080a678f7c'
    return json.loads(F.read_bytes())

