import hashlib,json,os
from pathlib import Path
BASE=Path(os.environ['LOCALAPPDATA'])/'ParkingClockGeometry'
CACHE=Path(os.environ['LOCALAPPDATA'])/'ParkingAnchorTransferGAT01'
REPORT=Path(__file__).resolve().parent.parent/'reports/anchor-transfer'
PIN='62148c4ffc60ff3508403e19a16160d28a2a6080f68ab4807c174813e5fd9579'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):
    # Preserve the preregistered Windows-local freeze byte for byte; portable reports use LF.
    body=json.dumps(d,indent=2,ensure_ascii=False)+'\n'
    p.write_bytes((body.replace('\n','\r\n') if p.parent==CACHE else body).encode('utf8'))
def models():
    p=BASE/'three-local.json'
    assert sha(p)==PIN==json.loads((BASE/'three-seal.json').read_bytes())['sealed']
    return json.loads(p.read_bytes())['models']

