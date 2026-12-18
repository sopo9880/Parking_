from lxio import *
sys.path.insert(0,str(R/'natural_vacancy_pairs'));from eval_pairs import endpoints,assignments,same
def main():
 f=D/'frozen.json';assert sha(f)==(D/'seal.txt').read_text();z=json.loads(f.read_bytes());pl=json.loads((D/'plan.json').read_bytes());old=ic.backing()[0];sites={};criteria=[]
 for site,rows in pl.items():
  bb=np.array(old[site]['anchors'])*[1280,720,1280,720];gt,_=endpoints(site,rows);m={k:np.zeros((3,3),int) for k in 'BLM'};un=0;days=set();pairinfo=[]
  for r,v in zip(rows,z[site]['rows'],strict=True):
   days.add(tuple(r['day']));l,b=[assignments(bb,gt[str(k)]) if str(k) in gt else {} for k in r['id']];w={k:0 for k in m}
   for i in range(len(bb)):
    if i not in l or i not in b or not same(l[i][1],b[i][1]):un+=1;continue
    y=b[i][0]-l[i][0]
    for k,t in m.items():
     h=v['arms'][k][i];t[y+1,h+1]+=1;w[k]+=y==0 and h!=0
   pairinfo.append(w)
  B,L,M=[m[k] for k in 'BLM'];sz=L.sum(1);fp=lambda v:v[1,0]+v[1,2];c=[len(days)>=8 and len(rows)>=24,min(sz[0],sz[2])>=10,fp(B)>0 and fp(L)<=.75*fp(B),B[2,2]>0 and L[2,2]>=.9*B[2,2],B[0,0]>0 and L[0,0]>=.9*B[0,0],fp(L)<fp(M) and L[0,0]+L[2,2]>=M[0,0]+M[2,2]];c=list(map(bool,c));criteria.append(c);sites[site]=dict(matrices={k:a.tolist() for k,a in m.items()},reference_and_pred_order=['leaving','stable','arriving'],pairs=len(rows),days=len(days),unknown=un,stable_errors_by_pair=pairinfo,median_absolute_log_gain=z[site]['gains'],criteria=c);print(site,sites[site]['matrices'],c)
 dump(O/'results.json',dict(seal=sha(f),plan=sha(D/'plan.json'),sites=sites,criteria=list(map(all,zip(*criteria)))))
if __name__=='__main__':main()
