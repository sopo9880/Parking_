from statistics import median as med
def calculate(d):
 z={}
 for k in 'OSD':
    xs=[x for x in d['blocks'] if x['arm']==k];assert len(xs)==3 and {x['block'] for x in xs}=={0,1,2};z[k]=dict(first=med(x['real_ms'][0] for x in xs),second=med(x['real_ms'][1] for x in xs),steady=med(v for x in xs for v in x['real_ms'][2:]),total=med(x['total_first_ms'] for x in xs),pre=med(sum(x['pre_ms']) for x in xs),worst_first=max(x['real_ms'][0] for x in xs))
 a,b,c=z['O'],z['S'],z['D'];same=sum(sum(x) for x in d['matched']);g=[same==36,c['first']<=.5*a['first'],c['first']<=.85*b['first'],c['total']<=1.10*a['total'],c['steady']<=1.10*a['steady'],c['worst_first']<=100];return dict(by=z,match=same,criteria=g,passed=sum(g))

