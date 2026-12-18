def calc(d):
 group=d['data'];f=group['field']['m'];R={k:{m:r['Y']['rmse'] for m,r in a['m'].items()} for k,a in group.items()};rr=[a['R']/a['U'] for k,a in R.items() if k!='field' and a['U']>0];field=R['field']
 bars=[group['field']['N']==94 and len(R)==6 and all(a['N']//3>=9 for a in group.values()),field['R']<=.85*field['U'],field['R']<=field['E'],abs(f['R']['Y']['bias'])<=1e-9 and abs(f['T']['Y']['bias'])>=.15,len(rr)==5 and sum(x<=1 for x in rr)>=4 and max(rr)<=1.2,f['R']['H']['rmse']<=f['U']['H']['rmse'] and field['R']<=field['S']]
 return dict(criteria=bars,public_ratio=rr,field_Y={m:{s:v['Y'][s] for s in ('rmse','bias','mean')} for m,v in f.items()},field_H={m:v['H']['rmse'] for m,v in f.items()})

