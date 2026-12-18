from ep_io import *
def main():
 cv2.setNumThreads(1);rows=inventory();path=SRC/'public-private.bin';assert sha(path)==RAW['public'][0];data=[]
 with path.open('rb') as f:
    for split,group,i,j in sample(rows):
        if split=='dev':continue
        im=image(f,rows[i]);m=refmask(i,rows[i],im.shape);fg=foreground(im,m)
        cases=dict(N=tone(im),P=tone(shift(im,(16,-8))),H=tone(shift(im,(7,-11))),F=tone(fg),B=tone(shift(fg,(-12,8))),flat=make(im,m,'flat'),mosaic=make(im,m,'mosaic'))
        if j is not None:
            t=image(f,rows[j]);cases.update(native=t,added=shift(t,(16,-8)))
        ans={}
        for arm,target in cases.items():ans[arm],size=solve(im,target)
        d=dict(stage=split,group=group,bytes=size,shape=list(im.shape),ans=ans);data.append(d)
        if len(data)%20==0:print('sealed',len(data),flush=True)
 assert len(data)==104;wp=STORE/'decisions.json';put(wp,canonical(data));put(STORE/'seal.json',canonical(dict(hash=sha(wp),code={n:sha(P/n) for n in ('PROTOCOL_ko.md','edge_math.py','ep_io.py','freeze.py')})))
if __name__=='__main__':main()

