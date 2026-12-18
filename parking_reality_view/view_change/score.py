from bench import *
def independent(m,p):
 return np.array([[m[0,0]*x+m[0,1]*y+m[0,2],m[1,0]*x+m[1,1]*y+m[1,2]] for x,y in p])
def mederr(m,expected,p,pre=None):
 q=at(pre,p) if pre is not None else p
 dest=at(expected,q);got=at(m,p);assert np.allclose(got,independent(m,p)) and np.allclose(dest,independent(expected,q))
 e=np.linalg.norm(got-dest,axis=1);direct=sorted(math.hypot(g[0]-d[0],g[1]-d[1]) for g,d in zip(got,dest))[len(p)//2]
 assert abs(float(np.median(e))-direct)<1e-7
 return direct
def run():
 rows=inventory();seal=json.loads((OUT/'seal.json').read_bytes());hashes={g:hashlib.sha256() for g in seal['sha']};inputs=[]
 for stage,group,i,j in sample(rows):
    b=(STORE/f'{i}.json').read_bytes();hashes[stage].update(hashlib.sha256(b).digest());inputs.append(json.loads(b))
 assert {k:h.hexdigest() for k,h in hashes.items()}==seal['sha']
 out={}
 for ob in inputs:
    group=ob['group'];sh=ob['shape'];p=points(sh);pr=ob['pred']
    for kind,results in pr.items():
     if kind=='native':continue
     for key,val in results.items():
        v=out.setdefault(group,{}).setdefault(kind,{}).setdefault(key,[0,0,0,0,0,0]);v[0]+=1
        if val is None:continue
        m=np.array(val);v[1]+=1
        if kind in ('mosaic','flat'):continue
        pre=None
        if kind=='native_plus':
            if pr['native'][key] is None:continue
            pre=np.array(pr['native'][key])
        exp=known(sh,'rotate' if kind=='native_plus' else kind)
        e=mederr(m,exp,p,pre);v[2]+=int(e<=1.5);v[5]+=1
        # Diagnostic clipped errors for all finite fits; abstention never counted correct.
        v[4]+=round(1e3*min(e,100))
        if kind!='native_plus':
            alarm=float(np.median(np.linalg.norm(at(m,p)-p,axis=1)))>=4;v[3]+=int(alarm!=(kind!='fixed'))
 put(OUT/'counts.json',canonical(dict(fields=['n','fit','correct','alarm_wrong','error_millipixel_sum_capped100','scorable'],groups=out)));print('scored',len(inputs))
if __name__=='__main__':run()

