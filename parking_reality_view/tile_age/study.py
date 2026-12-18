from pathlib import Path
import sys,hashlib,json,zipfile
P=Path(__file__).resolve().parent;O=P.parent/'reports/tile-age';sys.path[:0]=[str(P.parent/'frame_freshness'),str(P.parent/'vehicle_masks')]
from data import source,fetch
from records import ARCHIVE,source_digest
from tile import cv2,np,cases,patches,descriptor,evaluate
from tar_stats import empty,add,calc
def group():return dict(n=0,location=[0]*4,arms=empty())
def process(row,frames,j):
    row['n']+=1;row['location'][j]+=1;add(row['arms'],cases(frames,j),j)
def main():
    cv2.setNumThreads(1);source_digest();public=[];field=[group() for i in range(3)]
    with zipfile.ZipFile(ARCHIVE) as f:
        for cam in range(1,6):
            r=group()
            for i,first in enumerate(range(63,243,3)):
                fr=[cv2.imdecode(np.frombuffer(f.read(f'c{cam}/{j:08}.jpg'),np.uint8),cv2.IMREAD_COLOR) for j in range(first,first+3)];process(r,fr,(cam+i)%4)
            public.append(r);print('public view',cam,flush=True)
    path,rows=source('site');rows=sorted(rows,key=lambda v:v['pts']);assert len({r['pts'] for r in rows})==166;rows=rows[-124:]
    with path.open('rb') as f:
        for i in range(41):
            fr=[list(fetch(f,r)) for r in rows[i*3:i*3+3]];assert len(fr)==3 and all(len(t)==3 for t in fr)
            for j in range(3):process(field[j],[v[j] for v in fr],(i+j)%4)
    d=dict(groups=dict(epfl=public,field=field),code={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('PROTOCOL_ko.md','study.py','tile.py','tar_stats.py')});q=calc(d)
    for k,v in [('measurements',d),('summary',q)]:(O/(k+'.json')).write_text(json.dumps(v,indent=1,sort_keys=True)+'\n','utf8',newline='\n')
    print(json.dumps(dict(rates=q['rates'],criteria=q['criteria'],loc=q['location'])),flush=True)
if __name__=='__main__':main()

