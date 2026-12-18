"""Post-hoc CPU microbenchmark, original synthetic rasters only; no capture/transport."""
import sys,time,json
from pathlib import Path
import numpy as np
from demo import scenes
from pack_scene import OUT
from codec import choose
from allocate import solver
def run():
    results={}
    for n in (6,24,48):
        batch=(scenes()*8)[:n]
        timings={'uniform':[],'adaptive':[],'allocation_only':[]}
        for loop in range(10):
            seq=('uniform','adaptive') if loop%2==0 else ('adaptive','uniform')
            for t in seq:
                before=time.perf_counter_ns()
                if t=='uniform':
                    for m in batch:choose(m,16)
                else:
                    q=[]
                    for m in batch:
                        levels=[]
                        for k in (8,16,20):
                            a,_,s=choose(m,k);levels.append(round(1e6*s[a]))
                        q.append(levels)
                    mark=time.perf_counter_ns();solver(q,44*n);end=time.perf_counter_ns()
                    if loop>=2:timings['allocation_only'].append((end-mark)/1e6)
                after=time.perf_counter_ns()
                if loop>=2:timings[t].append((after-before)/1e6)
        results[str(n)]={k:{'median_ms':float(np.median(v)),'p90_ms':float(np.quantile(v,.9)),'rounds':len(v)} for k,v in timings.items()}
    (OUT/'timing.json').write_text(json.dumps(results,indent=1,sort_keys=True)+'\n','utf8')
    print(json.dumps(results))
if __name__=='__main__':run()
