from ax_io import *
from axis_stats import summary
import cv2
def agg():return dict(n=0,hit15=0,sum_deg=0.,above45=0)
def main():
    rows,gs=cohort();seal=json.loads((STORE/'seal.json').read_bytes());assert digest()==seal['predictions'] and sha((STORE/'fit.json').read_bytes())==seal['fit']
    for k,h in seal['code'].items():assert h==sha((HERE/k).read_bytes())
    count=Counter()
    def target_ax(poly):
        u,an,_=polygon(poly)
        cv=cv2.moments(np.array(poly,np.float32).reshape(-1,1,2));xx,yy,xy=[cv[k]/max(1e-30,cv['m00']) for k in ('mu20','mu02','mu11')];w,v=np.linalg.eigh([[xx,xy],[xy,yy]]);d=(w[1]-w[0])/max(1e-12,sum(w))
        if abs(d-an)>3e-4:raise AssertionError((d,an))
        if an>=.2:
            vv=v[:,1];z=(vv[0]**2-vv[1]**2,2*vv[0]*vv[1]);assert angle(u,z)<.04
        count['polygons']+=1;return u,an
    def add(z,u,v):
        a=float(angle(u,v));dt=(math.atan2(u[1],u[0])-math.atan2(v[1],v[0]))/2;ck=math.degrees(abs((dt+math.pi/2)%math.pi-math.pi/2));assert abs(a-ck)<2e-5
        z['n']+=1;z['hit15']+=int(a<=15+1e-9);z['above45']+=int(a>45+1e-9);z['sum_deg']+=a;count['angles']+=1
    out={}
    for g in EV:
        cars,spots=target(g,gs[g]);s={t:{k:agg() for k in ks} for t,ks in [('bay','BSGL'),('body','BS'),('body_to_bay','O')]};m=Counter();nfall=0
        for r,packet in zip(gs[g],json.loads(path(g).read_bytes()),strict=True):
            assert r[0]==packet['pixel'];nfall+=packet['fallback'];k=r[2];m['images']+=1
            if k not in cars or k not in spots:m['missing_frame']+=1;continue
            boxes,x,f=inputs(r,rows);match,poly,meta=reference(cars[k],spots[k],boxes);m.update(meta);ca={a['car_id']:a for a in cars[k][1] if 'car_id' in a}
            for i,j,_,_ in match:
                gaxis,ga=target_ax(poly[j]);car=ca[spots[k][1][j]['car_id']];pr={key:np.asarray(arr[i]) for key,arr in packet['pred'].items()}
                if ga>=.2:
                    for key in 'BSGL':add(s['bay'][key],pr[key],gaxis)
                else:m['round_bay']+=1
                ps=car.get('segmentation',[])
                if len(ps)!=1 or len(ps[0])<6:m['multipart_or_absent_body']+=1;continue
                sa,va=target_ax(np.asarray(ps[0]).reshape(-1,2))
                if va>=.2:
                    for key in 'BS':add(s['body'][key],pr[key],sa)
                    if ga>=.2:add(s['body_to_bay']['O'],sa,gaxis)
                else:m['round_body']+=1
        out[g]=dict(counts=m,scores=s,fallback=nfall);print('checked',g,m['matched'],s['bay']['L']['n'],flush=True)
    d=dict(sites=out,checks=count,dev=seal['groups']);z=summary(d);put(OUT/'measurements.json',canonical(d));put(OUT/'summary.json',canonical(z));put(OUT/'method-seal.json',canonical(dict(code=seal['code'],public_source=seal['source'])))
    print('RESULT',json.dumps(z['macro']),z['criteria'],count,flush=True)
if __name__=='__main__':main()
