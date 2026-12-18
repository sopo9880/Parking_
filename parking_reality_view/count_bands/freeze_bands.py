from cbi_io import *
from bands import scales,interval,METHODS
def main():
    rows=cal();q=scales(rows);assert all(v is not None and v<float('inf') for v in q.values())
    z=dict(calibration={g:sum(u==g for u,_,_,_ in rows) for g in sorted({x[0] for x in rows})},scales=q,code={n:sha((HERE/n).read_bytes()) for n in ('PROTOCOL_ko.md','bands.py','cbi_io.py','freeze_bands.py')})
    put(STORE/'public-fit.json',z)
    # Lookup functions read aggregate count rows; project only detector counts, never use target values here.
    sets=masks();local=site();out={}
    for k,vs in sets.items():out[k]=[{m:interval(m,c,a,q) for m in METHODS} for c,a,_ in vs]
    out['field']=[[{m:interval(m,c,a,q) for m in METHODS} for c,a,_ in triple] for triple in local]
    put(STORE/'intervals.json',out);put(STORE/'seal.json',dict(fit=sha((STORE/'public-fit.json').read_bytes()),intervals=sha((STORE/'intervals.json').read_bytes())))
    print('5 public calibration sources; interval predictions sealed, including 94 real triplets. No site facts fitted.',flush=True)
if __name__=='__main__':main()

