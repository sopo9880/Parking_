from ps_io import *
from ps_stats import calc
def blank():return dict.fromkeys(('pairs','ans','ok','bad','large','j32','j32ok','mv','mvok','sl','slok'),0)
def main():
 s=read(STORE/'seal.json');d=dict(scenes={},field=s['field'],distance_checks=0)
 for n in TEST:
    assert sha(path(n))==s['inputs'][str(n)]
    with np.load(path(n)) as w:pred=w['pred']
    tab={arm:{k:blank() for k in METH} for arm in 'NJD'}
    for h,j,a,b,ca,cb,ax,dyn,u in pairs(n):
        for mode,arm in enumerate('NJD'):
            sh=u if arm=='J' else np.zeros(2);cc,ii,jj=np.intersect1d(ca,cb,return_indices=True);valid=np.isfinite(ax[cc]).all(1)
            if arm=='D':valid &=dyn[cc]
            cc,ii,jj=cc[valid],ii[valid],jj[valid];true=ax[cc];m=dyn[cc];raw=b[jj]+sh-a[ii]
            for k,dd in zip(METH,pred[j,mode]):
                r=tab[arm][k];r['pairs']+=1;r['mv']+=int(m.sum());r['sl']+=int((~m).sum());is32=arm=='J' and j%3==2;r['j32']+=int(is32)
                if not np.isfinite(dd).all():continue
                r['ans']+=1;e=np.hypot(*(dd-sh));err=np.linalg.norm((raw-dd)-true,axis=1);other=np.hypot(*((b[jj]-a[ii]-true)+(sh-dd)).T);assert np.allclose(err,other,atol=1e-9)
                d['distance_checks']+=len(err);r['ok']+=int(e<=1);r['bad']+=int(e>3);r['large']+=int(np.linalg.norm(dd)>2);r['j32ok']+=int(is32 and e<=1);r['mvok']+=int((m&(err<=2)).sum());r['slok']+=int((~m&(err<=2)).sum())
    assert len(pred)==j+1;d['scenes'][str(n)]=tab;print('validated',n,flush=True)
 r=calc(d);put(OUT/'measurements.json',d);put(OUT/'summary.json',r);put(OUT/'method-seal.json',dict(code=s['code']));print('DONE',d['distance_checks'],r['criteria'],d['field'],flush=True)
if __name__=='__main__':main()

