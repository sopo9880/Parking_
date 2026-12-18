def calc(z):
 a={k:v['G'] for k,v in z.items()};cs=[a['N']['all3']>=.9*a['N']['n'],a['N']['wrong']==0,a['D']['absent']==0,a['U']['outside']==0,a['D']['double']==0 and a['D']['atleast']>=.9*a['D']['n'],sum(z[t]['E']['wrong']-a[t]['wrong'] for t in 'DU')>=10 and z['N']['E']['all3']-a['N']['all3']<=2];return dict(criteria=cs,passed=sum(cs))

