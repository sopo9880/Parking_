STAGES=('known','other_view','other_lot','shift','mixture','replay');METHODS='JFWL'
def calc(d):
 z={g:{m:[sum(x[g][m][j] for x in d['banks']) for j in range(3)] for m in METHODS} for g in STAGES};a={g:z[g]['L'] for g in STAGES};cs=[a['known'][0]>=.85*sum(a['known']),a['known'][1]==0,a['other_view'][1]<=.02*sum(a['other_view']) and a['other_lot'][1]==0,a['mixture'][1]<=.05*sum(a['mixture']),a['shift'][0]>=.75*sum(a['shift']),a['known'][0]>=z['known']['J'][0]+10 and a['mixture'][1]<=z['mixture']['J'][1]+1];return dict(total=z,criteria=cs,passed=sum(cs))

