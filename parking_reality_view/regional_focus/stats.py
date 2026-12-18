def metrics(z,k):
 t=z['alert'][k];b=t['B'];p=b['tp']/(b['tp']+b['fn']);f=b['fp']/(b['fp']+b['tn']);tfalse=t['T']['fp']/(t['T']['fp']+t['T']['tn']);lost=z['lost'];return dict(blur_hit=p,clean_false=f,tone_false=tfalse,ba=(p+1-f)/2,lost_capture=b['caught']/lost if lost else 0,random_capture=b['random4']/(4*lost) if lost else 0)
def calc(d):
 by={g:{k:metrics(z,k) for k in 'ARW'} for g,z in d['by'].items()};cs=[]
 for g,m in by.items():
    r=m['R'];cs.append([r['blur_hit']>=.90,r['clean_false']<=.05,r['tone_false']<=.05 and m['A']['tone_false']-r['tone_false']>=.10,r['lost_capture']>=.85,r['lost_capture']-r['random_capture']>=.2,r['ba']-m['W']['ba']>=.15]);
 checks=[all(q[i] for q in cs) for i in range(6)];return dict(by=by,criteria=checks,passed=sum(checks))

