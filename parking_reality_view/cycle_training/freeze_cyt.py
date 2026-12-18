from cycle import *
from cy_io import *
def main():
 fr,num,e=fragments(train());C.mkdir(exist_ok=True);saved={};checks=0
 for tri in combinations(range(1,5),3):
  for d in [4,8]:
   v=score_cyc(tri,d,fr);assert len(v)==540;checks+=len(v);g=''.join(map(str,tri))+'-'+str(d);saved[g]=choose(tri,v)
 f=C/'policies.json';dump(f,dict(cycles=saved,fragments=num,geometric_link_steps=e,patterns_scored=checks));(C/'seal.txt').write_text(sha(f),encoding='ascii');print('frozen',sha(f),checks)
if __name__=='__main__':main()
