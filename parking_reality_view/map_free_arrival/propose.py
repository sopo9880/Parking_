from resources import *
from math_change import boxes,match,visual
def main():
    F,_=inputs();out={};C.mkdir(exist_ok=True)
    for co in PIN:
        src,pred,field=source(co);out[co]={}
        for g,rows in src.items():
            frames={r['id']:r for r in all_images(g)};anc=np.asarray(F[g]['anchors'])*[1280,720,1280,720];out[co][g]=[]
            for row,packet in zip(rows,pred[g],strict=True):
                gr=[]
                for k,h,p in zip(row['id'],row['sha'],row['pixel'],strict=True):
                    a,b,im=read(frames[k]);assert (a,b)==(h,p);gr.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.int16))
                diff=gr[1]-gr[0];before,after=[boxes(z[field]) for z in packet];m=match(anc,after)
                B=sorted(j for i,j in m.items() if packet[0]['states'][i]=='clear' and packet[1]['states'][i]=='occupied')
                M=set(match(before,after).values());G=sorted(set(range(len(after)))-M);L=[];vis={}
                for j in G:
                    ok,dist=visual(diff,after[j]);vis[j]=dist
                    if ok:L.append(j)
                out[co][g].append(dict(B=B,G=G,L=L,vis=vis))
            print(co,g,len(rows),flush=True)
    dump(C/'proposals.json',out);print('sealed proposals',sha((C/'proposals.json').read_bytes()))
if __name__=='__main__':main()

