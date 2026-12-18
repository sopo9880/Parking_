from shared import *
from collections import Counter
def summarize(rows):
    arms={k:dict(n=len(rows),detected=sum(int(z[k]['H']) for z in rows),appearance_clear=sum(int(z[k]['V']) for z in rows),final_clear=sum(int(z[k]['vacant']) for z in rows)) for k in ['R','C','P']}
    return {'arms':arms,'car_only_final_rejection':sum(z['P']['vacant'] and not z['C']['vacant'] for z in rows),'sham_only_final_rejection':sum(z['C']['vacant'] and not z['P']['vacant'] for z in rows),'car_only_appearance_rejection':sum(z['P']['V'] and not z['C']['V'] for z in rows),'sham_only_appearance_rejection':sum(z['C']['V'] and not z['P']['V'] for z in rows)}
def crit(x):
    a=x['arms'];n=a['R']['n'];return [n>=15,n>0 and a['R']['final_clear']==n,n>0 and n-a['C']['final_clear']>=.80*n,n>0 and n-a['P']['final_clear']<=.15*n,n>0 and a['P']['appearance_clear']-a['C']['appearance_clear']>=.30*n,n>0 and a['C']['detected']>=.70*n]
def main():
    data=json.loads((C/'raw.json').read_bytes());assert data['seal']==sha((C/'plan.json').read_bytes());sites={g:summarize(x) for g,x in data['sites'].items()};out=dict(sites=sites,sealed_cases=data['seal'],sealed_measurements=sha((C/'raw.json').read_bytes()),criteria=[all(rr) for rr in zip(*(crit(x) for x in sites.values()))]);dump(O/'results.json',out);print(out)
if __name__=='__main__':main()

