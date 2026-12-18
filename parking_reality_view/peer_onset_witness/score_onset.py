from common import *
ARMS=['P0','P1','P2','N'];SPLITS=['all','strict']
def condition(x,y):return ('empty','arrival','departure','occupied')[2*x+y]
def main():
    md,_,_=inputs();pkt=C/'frozen.json';assert sha(pkt)==(C/'seal.txt').read_text();rows=json.loads(pkt.read_bytes());maps,truth=refs(md)
    cov=Counter();agg=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for c,day,a,b,m in rows:
        cov['pairs']+=1;dc=[truth.get((c,day,t)) for t in (a,b)]
        if None in dc:cov['missing_label_pairs']+=1;continue
        u,v=dc;cov['labelled_pairs']+=1;idx,strict=maps[c];allocated=set(idx.values());cov['unassigned_arrivals']+=sum(u[k]==0 and v[k]==1 for k in v if k not in allocated)
        cov['all_official_arrivals']+=sum(u[k]==0 and v[k]==1 for k in v);cov['unlinked_anchor_pairs']+=len(m[0])-len(idx)
        for split,mp in zip(SPLITS,(idx,strict)):
            for i,k in mp.items():
                y=condition(u[k],v[k])
                for group in ('all','g'+str((c-1)//3+1)):
                    e=agg[split][group];e['truth'][y]+=1
                    if m[4][i]=='1':e['paired'][y]+=1
                    for s,bb in zip(ARMS,m):
                        if bb[i]=='1':e[s][y]+=1
    def delta(z,arm):
        tr=z[arm]['arrival']-z['P0']['arrival'];err=sum(z[arm][k]-z['P0'][k] for k in ('occupied','empty','departure'));return tr,err
    allz=agg['all']['all'];s,d=delta(allz,'P1');t,f=delta(allz,'P2');n,_=delta(allz,'N')
    crit=[t>=25,t>=f,s>0 and 5*t>=3*s,d>0 and 2*(d-f)>=d,sum(delta(agg['all']['g'+str(k)],'P2')[0]>0 for k in (1,2,3))>=2,t>n]
    # Compress per-arm sufficient statistics (predicted positives by truth). All four confusion cells follow without rounding.
    r=dict(scope=dict(cameras=9,fit_days=15,test_days=8),coverage=cov,counts=agg,criteria=crit,seal=sha(pkt));dump(O/'results.json',r);print(cov,crit,allz)
if __name__=='__main__':main()
