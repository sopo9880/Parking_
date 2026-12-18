from paths import models,CACHE,sha,dump
from transfer import run
def main():
    md=models();rows=run(md)
    CACHE.mkdir(exist_ok=True)
    out=CACHE/'frozen.json'
    dump(out,rows); (CACHE/'seal.txt').write_text(sha(out),encoding='ascii')
    print('SEALED',sha(out),'pairs',len(rows),'strong support',sum(len(x['seeds'])>=3 for x in rows))
if __name__=='__main__':main()
