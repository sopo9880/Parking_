from sl_io import *
def main():
 cv2.setNumThreads(1);rows,gp=cohorts();path=SRC/'public-private.bin';assert sha(path)==RAW['public'][0];res={}
 with path.open('rb') as f:
    for g,(tr,te,pa) in gp.items():
        prior=[image(f,rows[i]) for i in tr];sel=layout(prior);cur={};natural=[]
        for i in te:
            im=image(f,rows[i]);m=refmask(i,rows[i],im.shape);fg=foreground(im,m);arms=dict(N=tone(im),P=tone(shift(im,(16,-8))),F=tone(fg),B=tone(shift(fg,(-12,8))),flat=make(im,m,'flat'),mosaic=make(im,m,'mosaic'));cur[str(i)]={k:run(im,v,sel) for k,v in arms.items()}
        for i,j in pa:
            a=image(f,rows[i]);b=image(f,rows[j]);natural.append([run(a,b,sel),run(a,shift(b,(16,-8)),sel)])
        res[g]=dict(tr=len(tr),te=len(te),cur=cur,natural=natural,same_st=len(set(sel['S'])&set(sel['T'])));print('sealed',g,flush=True)
 wp=STORE/'decisions.json';put(wp,canonical(res));put(STORE/'seal.json',canonical(dict(hash=sha(wp),code={n:sha(P/n) for n in ('PROTOCOL_ko.md','landmark.py','sl_io.py','freeze.py')})))
if __name__=='__main__':main()

