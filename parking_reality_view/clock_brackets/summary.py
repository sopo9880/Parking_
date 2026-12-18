"""Public standard-library aggregation of signed-bin counts."""
from collections import Counter
from pathlib import Path
import json,math,random,sys
OUT=Path(__file__).resolve().parents[1]/'reports'/'clock-brackets'
def p90(h):
    need=math.ceil(sum(h.values())*.9);n=0
    for k,v in sorted(h.items(),key=lambda kv:int(kv[0])):
        n+=v
        if n>=need:return int(k)
    return None
def collect(rows):
    out={}
    for m in 'RPMG':
        g=[z['methods'][m] for z in rows]
        a={key:sum(r[key] for r in g) for key in ('queries','reports','false','too_old','future','before','after')}
        for k in ('span_hist','age_hist'):
            cc=Counter()
            for r in g:cc.update(r[k])
            a[k+'_90']=p90(cc)
        dd=Counter()
        for r in rows:dd.update(r['pair_hist'].get(m,{}))
        a['paired_cm90']=p90(dd);a['paired_n']=sum(dd.values());a['coverage']=round(100*a['reports']/a['queries'],3);out[m]=a
    return out
def summary(stage):
    rows=json.loads((OUT/(stage+'-counts.json')).read_text())
    gs={r:collect([z for z in rows if z['regime']==r]) for r in sorted({z['regime'] for z in rows})}
    rs=[z for z in rows if z['regime'] in ('back','ahead')];gs['jumps']=j=collect(rs)
    gg=j['G'];rr=j['R'];criteria=[gg['false']==0,gg['coverage']>=55,rr['false']>0 and gg['false']<=.05*rr['false'],gs['normal']['G']['coverage']>=65,gs['queue']['G']['coverage']>=55,
                                gg['too_old']+gs['queue']['G']['too_old']+gs['normal']['G']['too_old']==0]
    scenes=sorted({z['scene'] for z in rs});vec=[(sum(z['methods']['G']['reports'] for z in rs if z['scene']==sn),sum(z['methods']['G']['queries'] for z in rs if z['scene']==sn)) for sn in scenes]
    rng=random.Random(62811);boot=[]
    for _ in range(2000):
        v=rng.choices(vec,k=len(vec));boot.append(100*sum(x for x,_ in v)/sum(y for _,y in v))
    boot.sort()
    return dict(groups=gs,criteria=criteria,coverage_clip_bootstrap_ci=[round(boot[49],3),round(boot[1949],3)],oracle=sum(r['oracle'] for r in rows),full_decisions=sum(r['methods']['G']['queries']*4 for r in rows))
if __name__=='__main__':
    for stage in sys.argv[1:]:
        j=summary(stage);dest=OUT/(stage+'-summary.json')
        if dest.exists():assert json.loads(dest.read_text())==j
        else:dest.write_text(json.dumps(j,sort_keys=True,indent=1)+'\n',encoding='utf-8')
        print(stage,j['criteria'],{k:(v['reports'],v['false'],v['too_old'],v['paired_cm90']) for k,v in j['groups']['jumps'].items()}, {k:j['groups'][k]['G']['coverage'] for k in ('normal','queue','sparse','echo_gap','bounce')},'bounce false',j['groups']['bounce']['G']['false'])
