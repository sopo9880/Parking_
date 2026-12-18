from pcio import *
from collections import Counter
sys.path.insert(0,str(R/'natural_vacancy_pairs'));from eval_pairs import endpoints,assignments,same
def main():
 f=D/'frozen.json';assert sha(f)==(D/'seal.txt').read_text();pred=json.loads(f.read_bytes());pairs,old=setup();sites={};cr=[]
 for name,rows in pairs.items():
  labs,_=endpoints(name,rows);a=np.array(old[name]['anchors'])*[1280,720,1280,720];tot={k:np.zeros((3,3),int) for k in 'KDASM'};na=0;pair_sums=[]
  for row,out in zip(rows,pred[name],strict=True):
   ab,bc=[assignments(a,labs[str(i)]) for i in row['id']];arm=np.asarray(out['K']);c=Counter()
   for i in range(len(a)):
    if i not in ab or i not in bc or not same(ab[i][1],bc[i][1]):na+=1;continue
    delta=bc[i][0]-ab[i][0];c[str(delta)]+=1
    for k in tot:tot[k][1+delta,1+out[k][i]]+=1
   pair_sums.append(dict(c))
  n=tot['K'].sum(1);hits=lambda u:tot[u][0,0]+tot[u][2,2];false=lambda u:tot[u][1,0]+tot[u][1,2];c=[n[2]>=20 and n[0]>=20,n[2]>0 and tot['K'][2,2]>=.7*n[2],n[0]>0 and tot['K'][0,0]>=.7*n[0],n[1]>0 and false('K')<=.03*n[1],hits('K')>max(hits('S'),hits('M')),hits('K')>=hits('D') and false('K')<=false('D') and (hits('K')>hits('D') or false('K')<false('D'))];c=list(map(bool,c));cr.append(c);sites[name]=dict(matrices={k:v.tolist() for k,v in tot.items()},ref_labels=['leaving','stable','arriving'],pred_labels=['leaving','stable','arriving'],unknown=na,pairs=len(rows),daily_count=len({tuple(z['day']) for z in rows}),reference_pairs=pair_sums,criteria=c);print(name,c,tot['K'].tolist(),na)
 dump(O/'results.json',dict(seal=sha(f),sites=sites,criteria=list(map(all,zip(*cr)))))
if __name__=='__main__':main()
