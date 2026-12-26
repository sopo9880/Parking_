"""No metrics or reference records are consulted until verified local seals exist for every view."""
from time import perf_counter as now
import csv
import supply as io
from supply import OUT,read,sha,fixed,NAMES
from compare import ARMS
import panel_eval
import stages
from evaluate_ive import export

PREV='29cd4f6e979ec02f18b0da55cb8cf87ea577a2e4d78506ab44f8c26a9c4c565a'


def ancestor():
    return read(fixed(io.ROOT/'reports/instance-evidence/metrics.json',PREV))


def judgement(site,points,pools):
    s=site['site']
    cam={a:v['camera']for a,v in s.items()}
    tl,bl,br=NAMES
    def qa(a,k,screen):
        return 10*cam[k][screen]['ae']<=9*cam[a][screen]['ae']
    def other(a,k,screen):
        return all(cam[k][q]['mae']<=cam[a][q]['mae']+.10 for q in NAMES if q!=screen)
    def audit(q):
        return q['pairs']['pool']['dropped'].get('two_possible',0)==0
    def loss(q):
        return q['shifts']['pool']['AR']['lost_fraction']<=.005
    targets=[pools[k]for k in ('public','new')]
    raw=targets[0]['original']['pool']
    covers=targets[0]['cover']['pool']
    fresh=targets[1]['original']['pool']
    cut=pools['whole']['cover']['pool']
    ans={'R':dict(BL=qa('A','R',bl),others=other('A','R',bl),
                  fewer_under=cam['R'][bl]['under']<cam['M'][bl]['under'],
                  distinct=all(audit(q) for q in targets),loss=all(loss(q) for q in targets))}
    for a,k in ('RJ','SK'):
        u=targets[0]['shifts']['pool'][a+k]['yield_per_added']
        ans[k]=dict(TL=qa(a,k,tl),others=other(a,k,tl),
                    small=raw[k]['small_rate50']-raw[a]['small_rate50']>=.03,
                    cover=covers[k]['post50']-covers[a]['post50']>=.03*covers[k]['partial'],
                    yield_metric=u is not None and u>=.80,
                    unseen=fresh[k]['small_hit50']>=fresh[a]['small_hit50'],cut=cut[k]['post50']>=cut[a]['post50'])
    decision={}
    for k in 'RJK':
        desk={u:direction*(s[k]['all'][u]-s['D']['all'][u])>=0 for u,direction in
             [('ae',-1),('change_hit',1),('joint',1),('stable_wrong',-1)]}
        desk['near20']=points['all'][k]['near20']>=38
        decision[k]=dict(primary=ans[k],primary_pass=all(ans[k].values()),
                         separate_positions=site['tww52'][k]['both']>0,prior=desk,
                         eligible_for_review=bool(all(ans[k].values()) and all(desk.values()) and
                                  (k=='R' or site['tww52'][k]['both']>0) and (k!='J' or all(ans['R'].values()))))
    return decision


def sheet(filename,records):
    with (OUT/filename).open('w',encoding='utf8',newline='') as f:
        names=dict.fromkeys(k for item in records for k in item)
        writer=csv.DictWriter(f,fieldnames=list(names),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def tables(m):
    site=[]
    for a,v in m['field']['site'].items():
        for k,data in {**v['camera'],'all':v['all'],'first30':v['first30'],'last94':v['rest94']}.items():
            site.append(dict(panel=k,arm=a,**data))
    paths=[]
    pub=[]
    cover=[]
    for dataset,v in m['public'].items():
        for stage,row in v['stages'].items():
            for k in ('N','T'):
                paths.append(dict(group=dataset,subset=stage,arm=k,**row[k]))
        for section,b in [('original',pub),('cover',cover)]:
            for cam,per in v[section].items():
                for a in ARMS:
                    b.append(dict(group=dataset,source=cam,arm=a,**per[a]))
    return {'field':site,'stages':paths,'public':pub,'partial':cover}


def run():
    start=now()
    ultimate=io.guard()
    refs=io.parents()
    baseline=ancestor()
    plan=read(io.PLAN)
    print('guards ok',sha(io.SEALED),flush=True)
    field=panel_eval.run(refs,baseline)
    points=panel_eval.point_eval(refs,baseline)
    print('field/points complete',round(now()-start,1),flush=True)
    data={}
    for group in ('public','whole','new'):
        data[group]=stages.public(refs,group,baseline)
        print(group,'complete',round(now()-start,1),flush=True)
    road=stages.road(refs,baseline)
    tests=judgement(field,points,data)
    result=dict(id='PDG01',base=PREV,plan=plan,run=ultimate['run'],seal=sha(io.SEALED),field=field,positions=points,
                public=data,road=road,decisions=tests,vehicle_id_truth=None,site_position_recall=None,
                site_duplicate_precision=None,jetson_benchmark=None,facility_unique_count=None)
    OUT.mkdir(exist_ok=True)
    export(OUT/'metrics.json',result)
    for name,records in tables(result).items():
        sheet(name+'.csv',records)
    print('PDG01',sha(OUT/'metrics.json'),round(now()-start,1))


if __name__=='__main__':
    run()
