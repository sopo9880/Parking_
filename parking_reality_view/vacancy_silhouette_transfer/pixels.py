def replace(base,donor,box,mask):
    out=base.copy();l,t,r,b=box;out[t:b,l:r][mask]=donor[t:b,l:r][mask];return out

