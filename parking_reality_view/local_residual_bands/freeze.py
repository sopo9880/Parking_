from qrc_io import *
from local_bands import Model
from functools import lru_cache
def main():
    cal,groups=source();q=scales([(g,c,a,y) for g,c,a,z,y in cal])['D'];m=Model(cal,q)
    assert len(cal)==875 and len(set(m.g))==5
    fit=dict(q=q,std=m.std.tolist(),groups={g:int((m.g==g).sum()) for g in sorted(set(m.g))},code={n:sha((HERE/n).read_bytes()) for n in ('PROTOCOL_ko.md','local_bands.py','qrc_io.py','freeze.py')});put(STORE/'fit.json',fit)
    @lru_cache(None)
    def pred(c,a,z):return m.bands(c,a,z)
    out={mode:{k:[pred(*(v[:3] if mode=='natural' else perturb(v[:3]))) for v in rows] for k,rows in groups.items()} for mode in ('natural','thinned')}
    out['field']=[[pred(*v[:3]) for v in tr] for tr in field()];put(STORE/'intervals.json',out);put(STORE/'seal.json',dict(intervals=sha((STORE/'intervals.json').read_bytes()),fit=sha((STORE/'fit.json').read_bytes())))
    print('Frozen public-fit intervals for two public conditions and actual 94 triplets.',flush=True)
if __name__=='__main__':main()

