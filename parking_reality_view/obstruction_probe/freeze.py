from common import *
from vop import *
def main():
 D.mkdir(exist_ok=True);old,ix,ep=inputs();out={}
 for name,s in old.items():
  a=grid(s['anchors']);frames=[]
  for g,j in zip(s['rows'],ep[name]['rows'],strict=True):
   i=g['index'];r=record(i);assert i==j['index']==r['index'] and r['pixel']==ix[i]['pixel'];h,m=maskhits(r['result']['H'],a,unpack);x=boxhits(r['result']['boxes'],a);ids=j['J'];hw=[ids[z] for z in np.where(warn(h[ids]))[0]];n=len(hw);frames.append(dict(index=i,J=ids,H=sorted(hw),X=sorted(quota(x[ids],n,ids)),M=sorted(quota(m[ids],n,ids))))
  out[name]=frames
 dump(D/'frozen.json',out);(D/'seal.txt').write_text(sha(D/'frozen.json'));print('sealed',sha(D/'frozen.json'))
if __name__=='__main__':main()

