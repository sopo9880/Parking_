from io_sgb import *
from budget import schedule,learn
def main():
 src=boxes();train={k:v for k,v in src.items() if 0<=k[1]<270};st=learn(train);out={}
 for tri in combinations((1,2,3,4),3):
  g=''.join(map(str,tri));out[g]={}
  for arm in ['Q','V','A','D']:
   used=[]
   def read(c,t):used.append((c,t));return src.get((c,t),[])
   z=schedule(tri,st,read,arm);assert len(z)==len(used)==270 and used==list(zip(z,range(330,600)));out[g][arm]=z
 C.mkdir(exist_ok=True);f=C/'schedule.json';dump(f,out);(C/'seal.txt').write_text(rms(f),encoding='ascii');print('sealed',rms(f))
if __name__=='__main__':main()
