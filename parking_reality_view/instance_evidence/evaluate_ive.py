"""Merge only aggregates into the research report. Enforce both locks before all joins."""
import csv
import json
from time import perf_counter as now
from records import after_lock,NAMES,sha,np,CACHE,R,read,ROOT
import field_eval as f
from transfer_eval import PARKS,public_eval,road_eval
from rules import ARMS
from edge_score import guarded,edge_score


def gates(field,pts,transfer):
    s=field['R']['scores']
    a,v,t=(s[k]['camera'] for k in 'AVS')
    p=transfer['photos']
    o=transfer['controlled']['pool']
    shifts=transfer['shifts']['pool']
    pools=p['pool']
    goal_v={
        'BL_10pct':v[NAMES[1]]['ae']*10<=9*a[NAMES[1]]['ae'],
        'other_camera_margin':all(v[k]['mae']<=a[k]['mae']+.10 for k in (NAMES[0],NAMES[2])),
        'distinct_pairs_lost_zero':transfer['pairs']['pool']['V_affected']['two_by_box_or_mask']==0,
        'mask50_loss':shifts['A_V']['mask_lost_fraction']<=.005,
        'neighbor_floor':all(p[n]['V']['adjacent_rate']>=p[n]['A']['adjacent_rate']-.005 for n in PARKS)}
    addition=shifts['V_S']['mask_net_per_add']
    goal_s={
        'TL_10pct':t[NAMES[0]]['ae']*10<=9*v[NAMES[0]]['ae'],
        'other_camera_margin':all(t[k]['mae']<=v[k]['mae']+.10 for k in NAMES[1:]),
        'small_3pp':pools['S']['small_rate50']-pools['V']['small_rate50']>=.03,
        'controlled_cover_3pp':o['S']['partial_rate']-o['V']['partial_rate']>=.03,
        'additional_yield':addition is not None and addition>=.80,
        'mask75_floor':all(p[n]['S']['mask75_f1']>=p[n]['V']['mask75_f1']-.01 for n in PARKS)}
    goal_all={k:(s['S']['all'][k]-s['A']['all'][k])*direct>=0 for k,direct in [
          ('ae',-1),('change_hit',1),('stable_wrong',-1),('joint',1)]}
    goal_all['near20']=pts['all']['S']['near20']>=pts['all']['A']['near20']
    return dict(V=goal_v,S=goal_s,full=goal_all,V_pass=all(goal_v.values()),S_pass=all(goal_s.values()),
                overall_pass=all(all(g.values()) for g in (goal_v,goal_s,goal_all)))


def export(path,doc):
    path.write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n',
                    encoding='utf8',newline='\n')


def csvout(filename,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with (R/filename).open('w',encoding='utf8',newline='') as f0:
        w=csv.DictWriter(f0,fieldnames=columns,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def main():
    start=now()
    locked=after_lock()
    guarded()
    prev,raw,fin=locked
    print('all inputs frozen',fin.digest,flush=True)
    y,_,arch=f.old.historical()
    field=f.score_field(locked,y,arch)
    points=f.point_eval(locked)
    print('field and spatial references',round(now()-start,2),flush=True)
    road=road_eval(locked)
    pub=public_eval(locked)
    additional=edge_score()
    print('public and controlled references',round(now()-start,2),flush=True)
    verdict=gates(field,points,pub)
    plan=raw.plan
    report=dict(id='IVE01',reference='40abe2bf5128422d69950408ab687fcd6d1feaef',
         seals=dict(parent=prev.sha,capture=raw.digest,resolved=fin.digest),rows=raw.lengths,
         engine={k:plan[k] for k in ('weights','anchor','settings','versions','widths')},
         resources={'capture':raw.env,'arbitration':fin.env},field=field,position=points,
         public=pub,road=road,extra=additional,checks=verdict,
         real_duplicate_precision=None,real_vehicle_recall=None,facility_unique=None,jetson_perf=None)
    R.mkdir(parents=True,exist_ok=True)
    export(R/'metrics.json',report)
    csvout('field.csv',[dict(source=src,arm=a,panel=key,**m) for src in 'RP'
        for a,res in field[src]['scores'].items() for key,m in {'all':res['all'],**res['camera']}.items()])
    csvout('public.csv',[dict(dataset=k,arm=a,**v)for k,s in pub['photos'].items()for a,v in s.items()])
    csvout('cover.csv',[dict(dataset=k,arm=a,**v)for k,s in pub['controlled'].items()for a,v in s.items()])
    csvout('edge.csv',[dict(dataset=k,arm=a,**v)for k,s in additional['camera_boundary'].items()for a,v in s.items()])
    print('result hash',sha(R/'metrics.json'))


if __name__=='__main__':
    main()
