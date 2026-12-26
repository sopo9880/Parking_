"""Supplemental paired inference after primary pass, before both sets of labels."""
from time import perf_counter as now
from edge_input import CACHE,vm,np,read,sha,write,fixed,HERE,payload,INVENTORY,slices
from records import rule_code,code,Lock,put,open_part,part,finish,BLOCK,BASE
from rules import decide

INVENTORY_HASH='2c7cee8c5fb808804d112808f5620af0a1a0f588d4640b52ef58980cb0b20fae'


def inventory():
    x=read(fixed(INVENTORY,INVENTORY_HASH))
    assert x['code']==sha(HERE/'edge_input.py') and x['prior_images']==3056
    assert len(x['images'])==256
    return x['images']


def prespecified():
    return dict(rules=rule_code(),sensor=code(),challenge=sha(HERE/'boundary.md'),app=sha(HERE/'edges.py'))


def edge_rows():
    seal=read(CACHE/'edge.json')
    plan=read(fixed(CACHE/'edge-plan.json',seal['plan']))
    assert plan['code']==prespecified()
    assert plan['inventory']==INVENTORY_HASH and plan['parent']==sha(CACHE/'capture.json')
    import json
    i=0
    for start,digest in zip(range(0,256,BLOCK),seal['pins']['edge'],strict=True):
        fixed(part('edge','edge',start)[1],digest)
        with open_part('edge','edge',start,seal['plan']).open('rb') as f:
            for line in f:
                x=json.loads(line)
                assert x['i']==i
                i+=1
                yield x
    assert i==256


def main():
    import psutil
    from capture import Wide,Sensor,torch
    t=now()
    assert not (CACHE/'edge.json').exists()
    raw=Lock('capture')
    items=inventory()
    plan_file=CACHE/'edge-plan.json'
    write(plan_file,dict(inventory=INVENTORY_HASH,code=prespecified(),parent=raw.digest))
    plan=sha(plan_file)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark=False
    x=Wide()
    m={a:Sensor(a) for a in ('SE','SN')}
    torch.cuda.reset_peak_memory_stats()
    for start in range(0,len(items),BLOCK):
        if part('edge','edge',start)[1].exists():
            open_part('edge','edge',start,plan)
            continue
        rows=[]
        for i in range(start,min(start+BLOCK,len(items))):
            row=items[i]
            img,h,p=payload(row['path'])
            assert (h,p)==(row['sha'],row['pixel'])
            y,r=row['crop']
            assert [y,r]==slices(i%128)
            item=dict(i=i)
            for tag,f in [('whole',img),('cut',img[y:r])]:
                packs={}
                for b in range(4):
                    a=BASE[(i+b)%4]
                    packs[a]=m[a](f,False) if a in m else x(a,f,False)
                item[tag]=dict(p=packs,d=decide(packs,f.shape[:2]))
            rows.append(item)
        put('edge','edge',start,plan,rows)
        print('edge',start+len(rows),len(items),round(now()-t,1),flush=True)
    finish('edge',plan,{'edge':len(items)},dict(wall_last_process_s=now()-t,
           torch_alloc=torch.cuda.max_memory_allocated(),torch_reserved=torch.cuda.max_memory_reserved(),
           peak_working_set=psutil.Process().memory_info().peak_wset))


if __name__=='__main__':
    main()
