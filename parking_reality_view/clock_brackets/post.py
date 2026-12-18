"""Post-freeze diagnostics: independent integer truth checks and queue refusal causes."""
from fixture import *
from brackets import Received,proposals,select
def post(stage):
    reference={(r['scene'],r['regime']):r for r in read(OUT/(stage+'-counts.json'))}
    checks=0;out={}
    for sn in STAGES[stage]:
        for regime in REGIMES:
            fr,pr,truth=network(sn,regime);recv=Received(fr,pr);arr=np.load(private()/f'ct-{sn}-{regime}.npy');r=reference[sn,regime]
            z=out.setdefault(regime,{'usable':{m:0 for m in MODES},'G_before':0,'G_after':0,'queries_before':0,'queries_after':0,'G_false_by_first_half':[0,0],'G_without_timely_panel':0,'G_no_joint_interval':0,'G_queue_audited_rejects':0})
            for mi,m in enumerate(MODES):
                summary=[0,0,0,0]
                for realNow,row in zip(QS.tolist(),arr[:,mi].tolist()):
                    checks+=1
                    if m=='G':z['queries_before' if realNow<4500 else 'queries_after']+=1
                    if row[0]<0:
                        if m=='G' and regime in ('queue','echo_gap','sparse'):
                            views=[proposals(fs,ps)['G'] for fs,ps in recv.at(realNow)]
                            possible=all(any(realNow-80<=l<=h<=realNow for l,h,_ in v) for v in views)
                            assert select(views,realNow) is None
                            z['G_no_joint_interval' if possible else 'G_without_timely_panel']+=1;z['G_queue_audited_rejects']+=1
                        continue
                    ts=sorted(10*truth[key] for key in row);bad=ts[-1]-ts[0]>10;old=realNow-ts[0]>80;future=ts[-1]>realNow
                    for i,flag in enumerate((True,bad,old,future)):summary[i]+=int(flag)
                    z['usable'][m]+=int(not (bad or old or future))
                    if m=='G':
                        z['G_before' if realNow<4500 else 'G_after']+=1;z['G_false_by_first_half'][realNow>=4500]+=int(bad)
                assert summary==[r['methods'][m][k] for k in ('reports','false','too_old','future')]
    result=dict(rechecked_decisions=checks,mismatches=0,regimes=out)
    dest=OUT/(stage+'-diagnostic.json')
    if dest.exists():assert read(dest)==result
    else:dump(dest,result)
    print(stage,checks,out['queue'],flush=True)
if __name__=='__main__':
    for st in sys.argv[1:]:post(st)
