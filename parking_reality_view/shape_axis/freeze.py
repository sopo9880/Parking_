from ax_io import *
def main():
    rows,gp=cohort();hashes=validate();sets=[];n={};nf=0
    for g in DEV:
        cars,sp=target(g,gp[g]);xx=[];yy=[]
        for r in gp[g]:
            k=r[2]
            if k not in cars or k not in sp:continue
            boxes,x,f=inputs(r,rows);ok,pol,_=reference(cars[k],sp[k],boxes)
            for i,j,c,area in ok:
                axis,a,_=polygon(pol[j])
                if a>=.2:xx.append(x[i]);yy.append(axis)
        assert len(xx)>=12,(g,len(xx));sets.append((np.array(xx),np.array(yy)));n[g]=len(xx)
    par=fit(sets);put(STORE/'fit.json',canonical(dict(groups=n,par=par)));print('fit',n,flush=True)
    for g in EV:
        rec=[]
        for r in gp[g]:
            b,x,f=inputs(r,rows);pr,fg=infer(b,x,par);nf+=fg+f;rec.append(dict(pixel=r[0],pred={k:v.tolist() for k,v in pr.items()},fallback=f+fg))
        put(path(g),canonical(rec));print('sealed',g,len(rec),flush=True)
    put(STORE/'seal.json',canonical(dict(predictions=digest(),fit=sha((STORE/'fit.json').read_bytes()),groups=n,source=list(hashes),fallback=nf,code={k:sha((HERE/k).read_bytes()) for k in ('PROTOCOL_ko.md','ax_io.py','axis_math.py','freeze.py')})))
if __name__=='__main__':main()
