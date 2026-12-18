from source import *
from design import rank
def main():
    data=source(False);r={k:rank(v,k) for k,v in data.items()};put(STORE/'rank.json',r);put(STORE/'seal.json',dict(ranking=sha((STORE/'rank.json').read_bytes()),code={n:sha((P/n).read_bytes()) for n in ('design.py','source.py','freeze.py','PROTOCOL_ko.md')}));print('outcome-blind ranks sealed',len(r),sum(map(len,r.values())))
if __name__=='__main__':main()

