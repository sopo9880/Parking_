def changes(o,h,m):
 assert len(o)==len(h)==len(m) and all(isinstance(k,bool) for k in m)
 z=[(v if k else u) for u,v,k in zip(o,h,m)];p=[];a=[];x=[];sw=[];shift=[];scene=[]
 for j in range(1,len(z)):
    d=z[j]-z[j-1];same=(h[j] if m[j-1] else o[j])-z[j-1];mode=z[j]-(h[j] if m[j-1] else o[j]);assert d==same+mode
    da=o[j]-o[j-1];chg=m[j]!=m[j-1];p.append(d);a.append(da);x.append(da if chg else d);sw.append(chg);shift.append(mode);scene.append(same)
 return dict(P=p,A=a,X=x,switch=sw,shift=shift,scene=scene,z=z)
def drift(d):
 v=c=0
 for x,p in zip(d['X'],d['P'],strict=True):v+=x-p;c=max(c,abs(v))
 return [v,c]

