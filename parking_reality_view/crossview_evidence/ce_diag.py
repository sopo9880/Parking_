"""CE01-D: a fixed ancillary question, never a second chance at the main decision."""
from ce_io import np, sys, digest, pin, stage, write_stage
from change import centered, margins, support
import ce_field as field


def config():
    return dict(parent=digest("field"), code=pin(["ce_diag.py","DIAGNOSTIC_ko.md"]))


def remove(x):
    """Deflate one rank via its orthogonal projector. Sign of the top vector is immaterial."""
    eig, vec = np.linalg.eigh(x.T @ x)
    v = vec[:, -1:]
    residual = x - (x @ v) @ v.T
    assert np.linalg.norm(residual @ v) < 1.e-8
    return (residual/np.maximum(1.e-9, np.linalg.norm(residual,axis=0)),
            float(eig[-1]/max(1.e-12,eig.sum())))


def matrix(block):
    a,b,ids = block
    x,u = centered(a)
    y,v = centered(b)
    l,p = remove(x)
    r,q = remove(y)
    return x.T @ y, l.T @ r, (u,v,ids), [p,q]


def peak(scores):
    i,j = map(int, np.unravel_index(scores.argmax(), scores.shape))
    value = float(scores[i,j])
    others = np.r_[np.delete(scores[i],j), np.delete(scores[:,j],i)]
    return dict(i=i,j=j,s=value, gap=float(value-others.max()), close=int((others>value-.06).sum()))


def search(data, f, pair):
    raw, residual, proposals = [], [], []
    for lag in range(-2*f, 2*f+1):
        blocks = [field.align(x, f, pair, lag) for x in data]
        combined = tuple(np.concatenate(v,axis=0) for v in zip(*blocks))
        a,b,_,share = matrix(combined)
        sub = [matrix(x) for x in blocks]
        raw.append(dict(lag=lag, share=share, **peak(a)))
        residual.append(dict(lag=lag, **peak(b)))
        mask = (b>=.50) & margins(b) & (sub[0][1]>=.30) & (sub[1][1]>=.30)
        links = []
        for i,j in zip(*np.where(mask), strict=True):
            counts = [support(u[:,i],v[:,j],ids) for _,_,(u,v,ids),_ in sub]
            if min(counts)>=2:
                links.append(dict(i=int(i),j=int(j),s=float(b[i,j]),blocks=counts))
        proposals.append(((len(links),sum(z["s"] for z in links),-abs(lag),-lag),lag,links))
    _, lag, links = max(proposals,key=lambda z:z[0])
    top = lambda z:(z["s"], -abs(z["lag"]), -z["lag"])
    return dict(lag=lag if links else None,links=links,best=max(raw,key=top),residual=max(residual,key=top))


def holdout(data, f, pair, record):
    raw = record["best"]
    a,b,blocks = field.align(data,f,pair,raw["lag"])
    x,u = centered(a)
    y,v = centered(b)
    # Diagnostic only: the largest rejected raw peak has no right to overturn the primary decision.
    post = dict(peak_followup=float(x[:,raw["i"]] @ y[:,raw["j"]]),
                blocks=support(u[:,raw["i"]],v[:,raw["j"]],blocks))
    if record["lag"] is None:
        return post, []
    a,b,blocks = field.align(data,f,pair,record["lag"])
    x,u = centered(a)
    y,v = centered(b)
    x,_ = remove(x)
    y,_ = remove(y)
    i,j = np.array([(r["i"],r["j"]) for r in record["links"]]).T
    offsets = range(12*f,len(x)-12*f+1,f)
    shifts = np.array([np.max((x[:,i]*np.roll(y[:,j],-t,axis=0)).sum(axis=0)) for t in offsets])
    out = []
    for l,r in zip(i,j,strict=True):
        z = float(x[:,l]@y[:,r])
        independent = support(u[:,l],v[:,r],blocks)
        p = min(1.,6*(1+int((shifts>=z-1.e-10).sum()))/(1+len(shifts)))
        out.append(dict(i=int(l),j=int(r),s=z,adjusted=p,blocks=independent,
                        ok=z>=.30 and independent>=5 and p<=.05))
    return post,out


def confounded():
    """Shared variation over many cells; only six also have a known local relation."""
    result = {}
    for f in field.RATES:
        rng = np.random.default_rng(734+f)
        rows = []
        for n in (294,294,579):
            s = rng.uniform(0,.025,size=(n*f,2,48))
            wave = np.repeat(rng.uniform(0,.55,size=n),f)
            s[:,:,:18] += wave[:,None,None]
            for i in range(6):
                ts = np.repeat(rng.uniform(.10,.50,n)*(rng.random(n)<.18),f)
                s[:,0,i] += ts
                s[:,1,14-i] += np.roll(ts,f)*.70
            rows.append(s)
        picked = search(rows[:2],f,(0,1))
        _, test = holdout(rows[2],f,(0,1),picked)
        target = {(i,14-i) for i in range(6)}
        guessed = {(v["i"],v["j"]) for v in test if v["ok"]}
        result[str(f)] = dict(truth=len(target), recovered=len(target & guessed),
                              false=len(guessed-target), selected=picked["lag"]/f if test else None)
    return result


def fit():
    stage("field",field.config())
    data = field.source()
    dev = [field.timeline(*data,t) for t in field.FIT]
    results = {}
    for a,b in field.PAIRS:
        results[f"{a+1}{b+1}"] = {str(f):search([r[f] for r in dev], f, (a,b)) for f in field.RATES}
    write_stage("diagnostic",config(),results)


def score():
    stage("field",field.config())
    trained = stage("diagnostic",config())
    held = field.timeline(*field.source(),field.TEST)
    result = {}
    for a,b in field.PAIRS:
        k = f"{a+1}{b+1}"
        chosen = {f:trained[k][str(f)] for f in field.RATES}
        scores, summary = {}, {}
        for f in field.RATES:
            record = chosen[f]
            post, scores[f] = holdout(held[f],f,(a,b),record)
            z = record["best"]
            summary[str(f)] = dict(raw=z["s"],gap=z["gap"],near_ties=z["close"],pc_share=z["share"],
                                   deflated=record["residual"]["s"], frozen=len(record["links"]),
                                   held=sum(v["ok"] for v in scores[f]), **post)
        result[k] = dict(rates=summary,decision=field.stable(chosen,scores))
    result["synthetic"] = confounded()
    write_stage("diagnostic-score",dict(parent=digest("diagnostic"), config=config()),result)
    print(result)


if __name__ == "__main__":
    {"fit":fit, "score":score}[sys.argv[1]]()
