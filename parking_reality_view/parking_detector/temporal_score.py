"""Compare fully sealed, causal predictions. Site reference rows never leave the computer."""
from settings_local import STORE,REPORT,BASE,sha,save,read,np,hashes
from temporal import LOCK,ARMS,MODES,records,seal,paths,ROOT
from scoring import difference,paired,report
from scale_score import score_row
from transfer_score import transitions
from aggregate import tabular
from collections import Counter,defaultdict
import sys


def validated(m,source):
    last=None
    stack=[]
    for z in records(m,source):
        if last!=z['scene']:
            stack=[]
            last=z['scene']
        assert z['past']==stack and all(t<z['t'] for t in stack)
        if not stack:assert z['S']==z['W']==z['U']
        if z['grid'] is not None:
            stack=(stack+[z['t']])[-2:]
        yield z


def public(m,original):
    from rate import public_labels
    _,labels=public_labels()
    data=[]
    kept=[]
    rates=defaultdict(Counter)
    for z in validated(m,'epfl'):
        key=z['key']
        k=int(key.split('/')[-1])
        assert z['grid']==k==z['t']
        gt=labels.get(key,np.empty((0,4)))
        base=None
        sample={}
        for s in MODES:
            b=np.asarray(z[s][0],float).reshape(-1,6)[:,:4]
            sample[s],hits=score_row(b,gt,(360,288),base)
            if s=='S':base=hits
            rates[s].update(same_boxes=int(z[s]==z['S']),count_changed=int(len(b)!=sample['S']['pred']))
        data.append(sample)
        if key in labels:kept.append(sample)
    assert (len(data),len(kept))==(726,649)
    result={}
    for mode,records in [('epfl',data),('epfl_file',kept)]:
        result[mode]={s:report(records,s,'S') for s in MODES}
        baseline=original[mode][m]
        for item in ('mae','tp','tp75','exact','reference','joint','fp','fn'):
            assert baseline[item]==result[mode]['S'][item]
    result['changed']=rates
    return result


def site(m,orig):
    sys.path.insert(0,str(BASE/'overlap_evidence'))
    from points import assignments,evaluations,references,archive
    refs=references()
    camera={p:int(c)-1 for c,t in refs.items() for p in t['all']}
    tests=defaultdict(list)
    for p,f,t,_,label,_,_ in evaluations(archive()):
        tests[str(f)].append((p,t,label))
    y=np.asarray(read(STORE/'field-counts-private.json')['truth'])
    schedules=[]
    shift=[]
    counts=defaultdict(list)
    positions=defaultdict(Counter)
    freq=defaultdict(Counter)
    review=0
    for row in validated(m,'site'):
        tick=row['grid']
        if tick is not None:
            schedules.append(tick)
            shift.append(tick/2-row['t'])
        if row['key'] in tests:review+=1
        for s in MODES:
            if tick is not None:
                counts[s].append([len(d) for d in row[s]])
                freq[s].update(panels=len(row[s]),same_boxes=sum(
                    int(z==a) for z,a in zip(row[s],row['S'],strict=True)))
            for p,t,label in tests.get(row['key'],[]):
                assert t==round(row['t'],6)
                positions[s][label]+=1
                if label!='OCCUPIED':continue
                i=camera[p]
                raw=(np.asarray(row[s][i],float).reshape(-1,6)[:,:4]/[864,486,864,486]).tolist()
                for d in (12,20,30):
                    hits,_=assignments(raw,refs[str(i+1)]['points'],'bottom'+str(d))
                    positions[s]['near'+str(d)]+=int(p in hits)
    assert schedules==list(range(2461)) and review==len(tests)==42
    assert max(shift)<.05 and min(shift)>=-1.e-8
    base=np.asarray(counts['S'])
    ans={}
    for s,values in counts.items():
        p=np.asarray(values)
        grid=p[::20]
        assert grid.shape==y.shape==(124,3)
        d=np.diff(p,axis=0)
        g=np.diff(grid-y,axis=0)
        metrics=dict(**difference(grid.ravel(),y.ravel()),**paired(grid.ravel(),base[::20].ravel(),y.ravel()))
        changes=transitions(grid,y)
        metrics.update(transitions=changes,delta_mae=np.mean(abs(g)),exact_three=int((grid==y).all(1).sum()),
                       camera_stats=[difference(x,v) for x,v in zip(grid.T,y.T,strict=True)])
        series=dict(total_panel_observations=p.size,n_transitions=d.size,
                    count_jumps=np.count_nonzero(d),mean_step=np.mean(abs(d)),
                    baseline_count_changed=np.count_nonzero(base!=p),max_step=np.max(abs(d)),
                    single_tick_return=int(((d[1:]==-d[:-1])&(d[1:]!=0)).sum()),same_boxes=freq[s]['same_boxes'])
        ans[s]=dict(grid=metrics,stream=series,proximity=positions[s])
    q=orig[m]
    for k,v in q['pooled'].items():
        if k not in ('better','same','worse','gained_exact','lost_exact'):
            assert v==ans['S']['grid'][k],k
    for k,v in positions['S'].items():assert q['positions'][k]==v
    return ans


def criteria(info,ep):
    answers={}
    raw=info['S']['grid']
    for s in ('U','W'):
        z=info[s]['grid']
        checks=dict(mae=z['mae']<raw['mae'],delta_mae=z['delta_mae']<raw['delta_mae'],
                    sign=z['transitions']['correct_sign']>=raw['transitions']['correct_sign'],
                    exact_change=z['transitions']['exact_change']>=raw['transitions']['exact_change'],
                    spurious=z['transitions']['spurious']<=raw['transitions']['spurious'],
                    near=info[s]['proximity']['near20']>=info['S']['proximity']['near20'],
                    f1=ep[s]['f1']>=ep['S']['f1'],joint=ep[s]['joint']>=ep['S']['joint'])
        answers[s]=dict(checks=checks,all=all(checks.values()))
    return answers


def main():
    assert LOCK.exists()
    digest=seal()
    first=read(REPORT/'metrics.json')
    second=read(REPORT/'scale.json')
    proof=read(LOCK)
    assert all(v['parent']==second['observations'] for rows in proof.values() for v in rows.values())
    runs={}
    tables=[]
    for m in ARMS:
        original=first if m!='I' else second
        out=public(m,original['public'])
        field=site(m,second['site']['results'])
        checks=criteria(field,out['epfl'])
        runs[m]=dict(public=out,site=field,gates=checks)
        for s in MODES:
            a=field[s]['grid']
            b=out['epfl'][s]
            tables.append(dict(model=m,mode=s,**{k:v for k,v in a.items() if not isinstance(v,(dict,list))},
                **{'delta_'+k:v for k,v in a['transitions'].items()},**field[s]['stream'],
                **field[s]['proximity'],**{'epfl_'+k:b[k] for k in ['mae','f1','tp','joint','gained','lost']},
                continuation=None if s=='S' else checks[s]['all']))
    old=STORE/'temporal/A-epfl-private.jsonl'
    if old.exists():
        assert sha(old)==sha(paths('A','epfl')[0])
    summary=dict(parent=second['observations'],seal=digest,protocol='22e80a0',costs=proof,
              code=hashes('temporal_score.py','scale_score.py','scoring.py','transfer_score.py','recount.py'),
              duplicate_public_control=True if old.exists() else None,results=runs)
    print('Temporal diagnostics',save(REPORT/'temporal.json',summary,True))
    tabular('temporal.csv',tables)


if __name__=='__main__':
    main()
