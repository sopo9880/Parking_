from pgio import *
def main():
 D.mkdir(exist_ok=True);sol={}
 for kind,man in source().items():
  ade=sp.source_man(kind);s={}
  for name,h in man.items():
   q=sp.D/kind/name;assert sha(q)==h;t=tips(np.asarray(Image.open(q))>=2);g=np.isin(sp.ade(kind,name,ade),[3,6,11]);s[name]=dict(pts=t,arms=choose(t,g))
  sol[kind]=s
 dump(D/'frozen.json',sol);(D/'seal.txt').write_text(sha(D/'frozen.json'));print('sealed',sha(D/'frozen.json'))
if __name__=='__main__':main()
