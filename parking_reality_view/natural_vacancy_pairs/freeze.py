from common import *
def pairs(g,images,old):
    olddates=sorted({tuple(r['date']) for r in old});lo=olddates[14];seen={str(r['key']) for r in old};pixels={r['pixel'] for r in old};pool=defaultdict(list)
    for a,b in zip(images,images[1:]):
        d=tuple(a['date']);ia,ib=map(str,[a['id'],b['id']]);gap=at(b)-at(a)
        if d<=lo or d!=tuple(b['date']) or ia in seen or ib in seen or not 180<=gap<=900:continue
        key=sha(('NVP01|'+g+'|'+ia+'|'+ib).encode());pool[d].append((key,a,b))
    for d in pool:pool[d].sort(key=lambda t:t[0],reverse=True)
    groups=sorted(pool,key=lambda d:sha(('NVP01|'+g+'|'+str(d)).encode()));out=[]
    for layer in range(4):
        for d in groups:
            if len(out)>=64:return out
            while pool[d]:
                _,a,b=pool[d].pop();j,k=str(a['id']),str(b['id'])
                if j in seen or k in seen:continue
                h1,p1,_=read(a);h2,p2,_=read(b)
                if p1==p2 or p1 in pixels or p2 in pixels:continue
                out.append(dict(day=d,id=[a['id'],b['id']],gap=at(b)-at(a),sha=[h1,h2],pixel=[p1,p2]));seen.update([j,k]);pixels.update([p1,p2]);break
    return out
def main():
    C.mkdir(exist_ok=True);F,ix=inputs();p={g:pairs(g,all_images(g),[r for r in ix if r['source']==g]) for g in F};dump(C/'pairs.json',p);print('pairs',[(g,len(v),len({tuple(r['day']) for r in v})) for g,v in p.items()],sha((C/'pairs.json').read_bytes()),flush=True)
if __name__=='__main__':main()

