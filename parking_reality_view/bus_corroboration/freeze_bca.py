from bca_io import *
from corroborate import novel
def main():
 D.mkdir(exist_ok=True);cs=[]
 for c in range(6):
  frames=readsource(c);assert len(frames)==242;past=frames[:121];cs.append([[novel(b,past) for b in row] for row in frames[121:]])
 f=D/'frozen.json';dump(f,cs);(D/'seal.txt').write_text(sha(f),encoding='ascii');print('sealed',sha(f))
if __name__=='__main__':main()

