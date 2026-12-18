from quota import *
from th_io import *
from time import perf_counter_ns
def main():
 check(IMG);cv2.setNumThreads(1);rows=[];old={};training={};bg={};times={'load_decode_resize_3_ms':[],'features_rank_3_ms':[]}
 with zipfile.ZipFile(IMG) as z:
  for c in range(6):
   imgs=[thumb(z,c,i) for i in range(1,122)];bg[c]=np.rint(np.median(imgs,axis=0)).astype(np.int16);hist=list(zip(*(features(a,bg[c]) for a in imgs)));training[c]=hist
   old[c]=[rank(hist[j][-1],hist[j]) for j in range(2)]
  for i in range(122,243):
   r={}
   for tri in [(0,1,2),(3,4,5)]:
    st=perf_counter_ns();frames=[thumb(z,c,i) for c in tri];mid=perf_counter_ns()
    for c,im in zip(tri,frames):r[c]=[rank(s,h) for s,h in zip(features(im,bg[c]),training[c])]
    end=perf_counter_ns();times['load_decode_resize_3_ms'].append((mid-st)/1e6);times['features_rank_3_ms'].append((end-mid)/1e6)
   rows.append(r)
 allc={''.join(map(str,t)):choices(t,rows,old) for t in [(0,1,2),(3,4,5)]};C.mkdir(exist_ok=True);f=C/'choices.json';dump(f,allc);(C/'seal.txt').write_text(sha(f),encoding='ascii');dump(C/'feature-ranks.json',dict(rows=rows,old=old));dump(O/'cost.json',dict(worker_threads=1,local_measured_triples=242,byte_equivalent_grayscale_72x58_times_3=12528,ms={k:percent(v) for k,v in times.items()}));print('sealed',sha(f))
if __name__=='__main__':main()
