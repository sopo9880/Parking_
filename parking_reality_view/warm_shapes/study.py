"""Single-agent sequential local subprocess timing. Refuse mixed old/new timing sessions."""
from pathlib import Path
import time,sys,subprocess,json,os,hashlib
from stat_wps import calculate
P=Path(__file__).resolve().parent;O=P.parent/'reports/warm-shapes';S=Path(os.environ['LOCALAPPDATA'])/'ParkingWarmShapes20261218';PLAN=('OSD','SDO','DOS')
def run():
 assert not list(S.glob('[012]_?.json')),'Prior timing block exists; keep it separate: do not mix or overwrite.'
 for i,order in enumerate(PLAN):
    for arm in order:
        print('begin fresh process',i,arm,flush=True);st=time.perf_counter_ns();subprocess.run([sys.argv[1],'-B',str(P/'worker.py'),str(st),str(i),arm],check=True)
def score():
 items=[];match=[];device=set();nonempty=[];counts=[]
 for i,order in enumerate(PLAN):
    block={}
    for arm in order:
        rec=json.loads((S/f'{i}_{arm}.json').read_bytes());assert rec['arm']==arm and rec['block']==i and rec['start']<=rec['entry']<rec['imports']<rec['ready'];device.add(rec['device']);seq=rec['pre']+[x[0] for x in rec['calls']];a=rec['ready'];deltas=[]
        for a0,b in seq:assert a<=a0<b<=rec['finish'];deltas.append(b-a0);a=b
        first=rec['calls'][0][0][1];assert sum(deltas[:len(rec['pre'])+1])<=first-rec['ready'];assert abs((first-rec['start'])-((rec['entry']-rec['start'])+(rec['imports']-rec['entry'])+(rec['ready']-rec['imports'])+(first-rec['ready'])))==0
        items.append(dict(block=i,arm=arm,entry_ms=(rec['entry']-rec['start'])/1e6,import_ms=(rec['imports']-rec['entry'])/1e6,setup_ms=(rec['ready']-rec['imports'])/1e6,pre_ms=[x/1e6 for x in deltas[:-6]],real_ms=[x/1e6 for x in deltas[-6:]],total_first_ms=(first-rec['start'])/1e6));block[arm]=[(x[1],x[2]) for x in rec['calls']]
    for arm in 'SD':match.append([v==w for v,w in zip(block['O'],block[arm])]);assert all(v[1]>=0 for v in block['O'])
    nonempty.append(sum(v[1]>0 for v in block['O']));counts.append(sum(v[1] for v in block['O']))
 assert len(device)==1;d=dict(blocks=items,matched=match,nonempty=nonempty,counts=counts,device=list(device)[0],shape_order=['wide','square']*3,code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('PROTOCOL_ko.md','worker.py','prepare.py','study.py','stat_wps.py')});O.mkdir(parents=True,exist_ok=True)
 for n,z in [('measurements',d),('summary',calculate(d))]:(O/(n+'.json')).write_text(json.dumps(z,indent=1)+'\n',encoding='utf8',newline='\n')
 print(calculate(d))
if __name__=='__main__':
 if len(sys.argv)>1:run()
 score()

