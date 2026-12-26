"""Validate all sources and all software pins before enabling any post-lock join."""
import json
from lab import ARMS, LAB, N, fixed, provenance, read, sha


class Sealed:
    def __init__(self):
        lock=read(LAB/'complete.json')
        self.sha=sha(LAB/'complete.json')
        self.plan=read(fixed(LAB/'plan.json',lock['plan']))
        self.prep=read(fixed(LAB/'inputs.json',self.plan['inputs']))
        self.lock=lock
        lengths={'P':N,'R':N,'Q':124,'points':42,'public':2544}
        assert set(lengths)==set(lock['parts']) and self.plan['lengths']==lengths
        assert self.plan['code']==provenance()
        self.summaries={s:read(fixed(LAB/'runs'/s/'engine.json',lock['summaries'][s])) for s in ('P','R')}
        self.records={}
        for source,n in lengths.items():
            files=[]
            part=lock['parts'][source]
            block=self.plan['block']
            for start,h in zip(range(0,n,block),part,strict=True):
                pin=fixed(LAB/'runs'/source/f'{start:05}.seal',h)
                meta=read(pin)
                assert meta['source']==source and meta['start']==start and meta['plan']==lock['plan']
                path=fixed(pin.with_suffix('.jsonl'),meta['sha'])
                with path.open('rb') as f:
                    assert sum(1 for line in f)==min(n-start,block)
                files.append((path,meta['sha']))
            self.records[source]=files

    def rows(self,source):
        i=0
        for path,h in self.records[source]:
            with fixed(path,h).open('rb') as f:
                for line in f:
                    r=json.loads(line)
                    assert r['i']==i and r['tick']==(20*i if source=='Q' else i)
                    assert set(r['arms'])==set(ARMS)
                    for arm,pack in r['arms'].items():
                        assert len(pack)==(1 if source=='public' else 3)
                        for v in pack:
                            assert ('m' in v)==(arm[0]=='S')
                            if 'm' in v:
                                assert len(v['b'])==len(v['m'])
                    yield r
                    i+=1
        assert i==self.plan['lengths'][source]
