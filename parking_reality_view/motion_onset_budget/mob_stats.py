def calc(d):
 from collections import defaultdict
 groups=d['groups'];evalg=groups[1:];by={};per={};worst={};rates={};details={}
 for step in (2,4):
    s=str(step);tot={};per[s]={};by[s]={};worst[s]={};details[s]={}
    for a in 'RCJ':
       bins=[0]*12;g_h=[];p_h={};gap=0;reads=0
       for z in evalg:
          gn=gh=0
          for key,arms in z['arms'].items():
             st,ph,off=map(int,key.split('/'))
             if st!=step:continue
             for j,v in enumerate(arms[a]):
                b=v['hist'];n=sum(b);h=sum(b[:3]);assert n==z['events'][j];gn+=n;gh+=h;bins=[x+y for x,y in zip(bins,b)];gap=max(v['maxgap'],gap);reads+=v['reads'];pp=z['period'][j];u=p_h.setdefault(pp,[0,0]);u[0]+=h;u[1]+=n
          g_h.append([gh,gn])
       n=sum(bins);tot[a]=sum(bins[:3])/n if n else 0;by[s][a]=g_h;per[s][a]=p_h;worst[s][a]=gap;details[s][a]=dict(hist=bins,capped_delay_seconds=.2*sum(i*x for i,x in enumerate(bins))/max(1,n),reads=reads)
    assert len({v['reads'] for v in details[s].values()})==1;rates[s]=tot
 r,j,c=[rates['2'][a]for a in 'RJC'];wins=sum(v[0]>w[0]for v,w in zip(by['2']['J'],by['2']['R']));good=all(per['2']['J'][k][0]>=per['2']['R'][k][0]for k in ('AM','PM'));gate=[j>=r+.05,wins>=3,j>=c+.02,good,rates['4']['J']>=rates['4']['R'],worst['2']['J']<=10]
 return dict(rates=rates,details=details,by_group=by,by_period=per,maxgap=worst,wins=wins,criteria=gate,events=sum(sum(g['events'])for g in evalg),dev=sum(groups[0]['events']),ticks=sum(g['L']for g in evalg),discard=sum(g['discard']for g in evalg))

