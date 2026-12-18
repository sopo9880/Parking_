"""After the preregistered verdict: diagnose failed intermediate leg only, no rescoring."""
from observe import *
def main():
    rows,br,gs=split();fh=fixed(SRC/'public-private.bin',RAW['public'][0]).open('rb');handles=[r for g in ex.SETS for r in ex.picture_list(g)];out={}
    for g in EV:
        f=[]
        for pix,i,k,h in gs[g][:2]:
            if h:
                ck,q,v=ex.read(handles[i]);assert (ck,q)==(br[i]['sha'],pix)
            else:
                v,=fetch(fh,rows[i]);assert pix==rows[i]['pixel']
            a=cv2.cvtColor(cv2.resize(v,(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY);f.append(est.features(a,'S'))
        u,v=est.matches(*f,False);m,ii=est.fit(u,v);out[g]=dict(tentative=len(u),fitted=m is not None,inliers=0 if m is None else int(ii.sum()))
    fh.close();put(OUT/'anchor-audit.json',canonical(out));print(out)
if __name__=='__main__':main()

