"""Run every decision on sealed detector results without exposing references."""
import psutil
from time import perf_counter as now
from records import (CACHE,BLOCK,Lock,priors,union,write,sha,part,open_part,put,finish,rule_code)
from rules import decide,per_image


def main():
    if (CACHE/'resolved.json').exists():
        raise SystemExit('Already sealed')
    t=now()
    raw=Lock('capture')
    prev=priors()
    assert raw.plan['prior']==prev.sha
    file=CACHE/'resolved-plan.json'
    write(file,dict(code=rule_code(),raw=raw.digest))
    pin=sha(file)
    for s,n in raw.lengths.items():
        t0=now()
        it=union(s,raw,prev)
        for start in range(0,n,BLOCK):
            last=min(start+BLOCK,n)
            if part('resolved',s,start)[1].is_file():
                open_part('resolved',s,start,pin)
                for i in range(start,last):
                    assert next(it)['i']==i
                continue
            records=[]
            for i in range(start,last):
                row=next(it)
                assert row['i']==i
                decisions=[decide(p,row['hw']) for p in per_image(row)]
                records.append(dict(i=i,key=row['key'],out=decisions))
            put('resolved',s,start,pin,records)
            if start%400==0 or last==n:
                print(s,last,n,round(now()-t0,2),flush=True)
        assert next(it,None) is None
    finish('resolved',pin,raw.lengths,dict(wall_last_process_s=now()-t,
           peak_working_set=psutil.Process().memory_info().peak_wset))


if __name__=='__main__':
    main()
