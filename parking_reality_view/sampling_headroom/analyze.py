from sho_io import *
from oracle import solve
def main():
 full,buf=inputsets();rows=[];sol={};C.mkdir(exist_ok=True)
 for tri in combinations(range(1,5),3):
  g=''.join(map(str,tri))
  for per in [1,2,4,8]:
   for mode in ['P','U']:
    tok=lambda c,k:(c,k) if mode=='P' else (k,)
    F=len({tok(c,k) for c in tri for k in full[c]});cells=[[{tok(c,k) for k in buf[c,t]} for c in tri] for t in range(330,600,per)]
    zz,v=solve(cells);v.update(trio=g,period=per,objective=mode,all_15hz=F,opportunities=len(cells));rows.append(v);sol[(g+'-'+str(per)+'-'+mode)]=zz
    print(g,per,mode,v['feasible'],v['bound'],flush=True)
    dump(C/'partial.json',dict(rows=rows,choices=sol))
 dump(C/'oracle-schedules.json',sol);r=dict(rows=rows,criteria=gates(rows),source=PIN,local_schedule_sha=sha(C/'oracle-schedules.json'));dump(O/'results.json',r);print(r['criteria'])
if __name__=='__main__':main()
