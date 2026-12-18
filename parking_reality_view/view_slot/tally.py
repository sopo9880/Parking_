STAGES=('known','other_view','other_lot','gamma','mixture','replay');METHODS='FGHJ'
def calc(d):
 z={g:{m:[sum(x[g][m][j] for x in d['banks']) for j in range(3)] for m in METHODS} for g in STAGES};a={g:z[g]['J'] for g in STAGES};cs=[a['known'][0]>=.90*sum(a['known']),a['known'][1]==0,a['other_view'][1]<=.02*sum(a['other_view']),a['other_lot'][1]==0,a['gamma'][0]>=.85*sum(a['gamma']),a['mixture'][2]>=.95*sum(a['mixture'])];return dict(total=z,criteria=cs,passed=sum(cs))

