from up_io import *
def main():
 D.mkdir(exist_ok=True);man=saved();s={};components=kept=0
 for name,h in man.items():
  f=rg.MASK/name;assert sha(f)==h;r=np.asarray(Image.open(f));v,c,n,k=parts(r);z=D/name;Image.fromarray(v.astype(np.uint8)+2*c.astype(np.uint8)).save(z);s[name]=sha(z);components+=n;kept+=k
 dump(D/'frozen.json',s);(D/'seal.txt').write_text(sha(D/'frozen.json'));print('seal',sha(D/'frozen.json'),len(s),components,kept)
if __name__=='__main__':main()
