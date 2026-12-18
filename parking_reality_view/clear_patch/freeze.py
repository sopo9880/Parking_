from vf_io import *
def main():
 cv2.setNumThreads(1);rows,gp=cohorts();path=SRC/'public-private.bin';assert sha(path)==RAW['public'][0];allr={}
 with path.open('rb') as f:
    for group,(tr,te,nat) in gp.items():
        ims=[image(f,rows[i]) for i in tr];g=grid(ims[0].shape);st=stability(ims,g);ss=layout(ims)['S'];m=np.stack([cover(refmask(i,rows[i],ims[0].shape),g) for i in tr]);res={}
        for i in te:
            im=image(f,rows[i]);now=cover(refmask(i,rows[i],im.shape),g);ch=choose(st,m,now);assert ss==ch['S'];res[str(i)]=ch
        allr[group]=res
 wp=STORE/'decisions.json';put(wp,canonical(allr));put(STORE/'seal.json',canonical(dict(hash=sha(wp),code={n:sha(P/n) for n in ('PROTOCOL_ko.md','clear_math.py','vf_io.py','freeze.py')})));print('sealed',sum(map(len,allr.values())))
if __name__=='__main__':main()

