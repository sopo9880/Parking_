from onset import pairs,peer_state,decide
from common import *
def main():
    model,src,days=inputs();rows=[]
    for tri in TRIOS:
        links,size=links_for(tri,model['-'.join(map(str,tri))])
        for c in tri:
            for d in days:
                s=src[c,d]
                for a,b in pairs(sorted(s)):
                    peer=peer_state(src,tri,c,d,a,b);columns=[[] for _ in range(5)]
                    for i in range(size[c]):
                        units={(k,j) for k,j,_ in links[c].get(i,[])}
                        decisions=decide(i in s[a],i in s[b],units,peer,size)
                        for l,m in zip(columns,decisions):l.append('1' if m else '0')
                    rows.append([c,d,a,b,[''.join(l) for l in columns]])
    C.mkdir(exist_ok=True);pkt=C/'frozen.json';dump(pkt,rows);(C/'seal.txt').write_text(sha(pkt),encoding='ascii');print('sealed pairs',len(rows),sha(pkt))
if __name__=='__main__':main()
