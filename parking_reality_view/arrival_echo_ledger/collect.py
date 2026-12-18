from ledger import group
from sources import *
def main():
    clusters=defaultdict(dict);md=models();rows=[]
    for c,d,a,b,data in source():clusters[(c-1)//3,d,a,b][c]=data
    graphs=[graph(md,tri) for tri in TRIOS]
    for (g,d,a,b),cs in sorted(clusters.items()):
        if len(cs)<2:continue
        base={(c,i) for c,q in cs.items() for i,f in enumerate(q[0]) if f=='1'};allp={(c,i) for c,q in cs.items() for i,f in enumerate(q[2]) if f=='1'}
        arms,m=group(base,allp,graphs[g]);rows.append([g,d,a,b,sorted(cs),arms,m])
    C.mkdir(exist_ok=True);q=C/'records.json';dump(q,rows);(C/'seal.txt').write_text(sha(q),encoding='ascii');print('sealed',len(rows),sha(q))
if __name__=='__main__':main()
