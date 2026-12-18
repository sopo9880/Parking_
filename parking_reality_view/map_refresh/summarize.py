from pathlib import Path
import json,random
OUT=Path(__file__).resolve().parents[1]/'reports'/'map-refresh'
def stats(c):
 n,nr,sz,cells,eq,ch,hit,fp,nan=c;div=lambda a,b:a/b if b else 0.
 return dict(n=n,received=nr,bytes=sz,eq=div(eq,cells),change=div(hit,ch),changed=ch,change_hits=hit,false_rate=div(fp,cells),false_count=fp,no_evidence=div(nan,cells),cells=cells)
def total(cams,k):return [sum(c[k][i] for c in cams) for i in range(9)]
def summary(obj):
 cams=obj['cameras'];ks=list(cams['1']);out={};rng=random.Random(44024)
 for name,groups in [('dev',[cams['1']]),('eval',[cams[k] for k in sorted(cams) if k!='1'])]:
    out[name]={k:stats(total(groups,k)) for k in ks}
 e=out['eval'];m=e['burst/M/warm'];r=e['burst/R/warm'];c=e['burst/C/warm']
 gates=[all(z['bytes']==20*z['n'] for k,z in e.items() if k.split('/')[1] in ('R','C','M')),m['change']>=r['change']+.03,m['false_count']<=c['false_count']*.9,m['eq']>=c['eq']-.01,e['clean/M/warm']['eq']>=e['clean/C/warm']['eq']-.01]
 groups=[cams[k] for k in sorted(cams) if k!='1'];ints=[[],[],[]]
 for _ in range(10000):
    b=rng.choices(groups,k=len(groups));bm,br,bc=[stats(total(b,'burst/'+mode+'/warm')) for mode in ('M','R','C')]
    for v,a in zip([bm['change']-br['change'],bm['false_rate']-bc['false_rate'],bm['eq']-bc['eq']],ints):a.append(v)
 out['bootstrap']=[[sorted(a)[249],sorted(a)[9749]] for a in ints];out['gates']=gates
 out['camera_change_gain_vs_R']={k:stats(cams[k]['burst/M/warm'])['change']-stats(cams[k]['burst/R/warm'])['change'] for k in sorted(cams)}
 return out
if __name__=='__main__':
 s=summary(json.loads((OUT/'counts.json').read_bytes()));(OUT/'summary.json').write_text(json.dumps(s,sort_keys=True,indent=1)+'\n','utf8')
 for k in ('clean','burst','iid'):
    print(k,[(m,*(round(s['eval'][k+'/'+m+'/warm'][z]*100,3) for z in ('eq','change','false_rate','no_evidence'))) for m in 'RCMAF'])
 print(s['gates'],s['bootstrap'])

