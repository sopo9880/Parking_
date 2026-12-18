"""Post-primary CPU-only microbench: no field model runtime, no actual latency claim."""
from pathlib import Path
from time import perf_counter_ns
import json,numpy as np,cv2
from estimate import *
def run():
 rng=np.random.default_rng(123);im=rng.integers(0,256,(480,640),np.uint8)
 for j in range(25):cv2.rectangle(im,(18*j,14*j),(18*j+40,14*j+35),int(j*9),3)
 d=np.zeros_like(im);d[180:320,100:550]=1
 rows={k:[] for k in ('reference_SIFT','target_SIFT_and_match','raw_fit','guard_fit','background_guard_fit')}
 for j in range(25):
    m=cv2.getRotationMatrix2D((320,240),(j%6)*.35,1.01);v=cv2.warpAffine(im,m,(640,480));t=perf_counter_ns()
    a=features(im,'S');z=perf_counter_ns();b=features(v,'S');p=matches(a,b,False);q=perf_counter_ns()
    solve(*p,im.shape);rr=perf_counter_ns();solve(*p,im.shape,True);ss=perf_counter_ns();solve(*p,im.shape,True,d);ee=perf_counter_ns()
    if j: 
        for k,n in zip(rows,(z-t,q-z,rr-q,ss-rr,ee-ss)):rows[k].append(n/1e6)
 out={k:{'p50_ms':round(float(np.median(v)),3),'p90_ms':round(float(np.percentile(v,90)),3)} for k,v in rows.items()}
 dest=Path(__file__).resolve().parents[1]/'reports/view-change/timing.json';dest.write_text(json.dumps(out,sort_keys=True,indent=1)+'\n','utf8');print(out)
if __name__=='__main__':run()

