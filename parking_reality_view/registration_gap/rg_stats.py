def calc(d):
 z=d['counts'];delta=lambda g,x,y:z[g]['pos'][x]-z[g]['pos'][y];cs=[delta('setup','A','I')>=.05*z['setup']['pos']['n'],delta('later','A','I')>=.05*z['later']['pos']['n'],all(z[g]['neg']['A']<=.01*z[g]['neg']['n'] for g in ('setup','later')),d['synthetic_ok']>=16,delta('later','A','O')>=.10*z['later']['pos']['n'],d['new']>=10 and d['newlarge']>=.5*d['new']];return dict(criteria=cs,passed=sum(cs))

