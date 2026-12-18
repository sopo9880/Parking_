from io_study import *
from witness import eligible,tally
sys.path.insert(0,str(P));from summarize import summary
from collections import Counter
sys.path.insert(0,str(ROOT/'bay_anchor'))
from anchor_data import data_for
def main():
    rows,gp,tails=split();seal=json.loads((STORE/'seal.json').read_bytes())
    assert all(sha((P/n).read_bytes())==h for n,h in seal['code'].items())
    by={};anns={}
    for g,blocks in gp.items():
        b=(STORE/(g+'.json')).read_bytes();assert sha(b)==seal['packets'][g];pack=json.loads(b);assert len(pack)==len(blocks)
        rec=[(rows[i]['pixel'],i,rows[i]['key'],0) for blk in blocks for i in blk];labels,anns[g]=data_for(g,rec,'cars')
        ctx=Counter({k:0 for k in 'n raw missing no_roi bad_id tails x1 x2 x3 span_minutes'.split()});ctx.update(raw=len(blocks),tails=tails[g]);ms={m:[0,0,0] for m in ('N','E','M','X','O','1','2','3')}
        for a,blk in zip(pack,blocks):
            assert a['pixel']==[rows[i]['pixel'] for i in blk]
            kk=[rows[i]['key'] for i in blk]
            if any(k not in labels for k in kk):ctx['missing']+=1;continue
            w,h=a['wh'];zs=[labels[k][0] or [0,0,w,h] for k in kk];roi=(max(0,*[z[0] for z in zs]),max(0,*[z[1] for z in zs]),min(w,*[z[0]+z[2] for z in zs]),min(h,*[z[1]+z[3] for z in zs]))
            if roi[0]>=roi[2] or roi[1]>=roi[3]:ctx['no_roi']+=1;continue
            ss=[eligible(labels[k][1],roi) for k in kk]
            if any(v is None for v in ss):ctx['bad_id']+=1;continue
            k=a['k'];ctx['x'+str(k)]+=1;ctx['n']+=1;ctx['span_minutes']+=int(kk[-1].split('/')[-1])-int(kk[0].split('/')[-1]);tt=tally(ss,k)
            for m,a0 in ms.items():
                for j,x in enumerate(tt[m]):a0[j]+=x
        by[g]=dict(ctx=dict(ctx),measures=ms);print(g,dict(ctx),flush=True)
    d=dict(cameras=by,annotation_sha256=anns,code=seal['code']);q=summary(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(q));print(q,flush=True)
if __name__=='__main__':main()

