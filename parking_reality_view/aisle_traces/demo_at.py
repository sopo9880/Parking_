"""Run the actual tracker and point support classifier on an invented two-car scene."""
import numpy as np
from config_at import OUT, write, need
from aisles import links, trace, cover


def toy():
    t=np.arange(75,dtype=np.int32)
    pass_line=np.column_stack((2+.5*t,t*0))
    stop=np.column_stack((28+t*0,2+.32*np.minimum(t,18)))
    p=np.stack([pass_line,stop],axis=1).reshape(-1,2)*5
    times=t.repeat(2)
    G=np.diag([.2,.2,1.])
    clouds=trace(G,times,p,links(times,p),15)
    road=np.stack([np.arange(2,40),np.zeros(38)],1)
    out={}
    for method in ('K','T'):
        a=clouds[method]
        out[method]=dict(road=road[cover(a,road),0].astype(int).tolist(),
                         rest=bool(cover(a,stop[-1:])[0]))
    need(out['K']['rest'] and not out['T']['rest'] and len(out['T']['road'])>20,'illustration')
    return out


if __name__=='__main__':
    write(OUT/'demo.json',toy())
