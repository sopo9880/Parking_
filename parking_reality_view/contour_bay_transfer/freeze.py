from pathlib import Path
import os,sys,json,hashlib
P=Path(__file__).resolve().parent;ROOT=P.parent;sys.path.insert(0,str(ROOT/'lower_contour_point'))
import observe as parent
from transfer import centre,midpoint
ST=Path(os.environ.get('CBT01_STORE',Path(os.environ['LOCALAPPDATA'])/'ParkingContourBayTransfer20261218'));OUT=ROOT/'reports/contour-bay-transfer';sha=parent.sha;put=parent.put
def main():
 s=json.loads((parent.ST/'seal.json').read_bytes());r=(parent.ST/'points.json').read_bytes();assert sha(r)==s['records'] and s['n']==128 and all(sha((parent.P/n).read_bytes())==h for n,h in s['code'].items());z=json.loads(r)
 for a in z:
    q=a['points'];q['C']=[centre(b) for b in a['boxes']];q['M']=[midpoint(c,e) for c,e in zip(q['C'],q['E'],strict=True)]
 put(ST/'pred.json',z);put(ST/'seal.json',dict(prior=sha((parent.ST/'seal.json').read_bytes()),records=sha((ST/'pred.json').read_bytes()),code={n:sha((P/n).read_bytes()) for n in ('PROTOCOL_ko.md','freeze.py','transfer.py')}));print('sealed 128 frames, five operational point methods')
if __name__=='__main__':main()
