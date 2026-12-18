from pathlib import Path
import json,hashlib,subprocess,unittest
from tree import aggregate
P=Path(__file__).resolve().parent;O=P.parent/'reports/open-pixel-ownership'
def main():
 rd=lambda f:json.loads((O/f).read_bytes());hs=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();tab=rd('measurements.json');z=rd('summary.json');s=rd('seal.json');ck=rd('independent_checks.json');assert z==aggregate(tab)and all(hs(P/n)==h for n,h in s['code'].items())and s['pairs']==ck['pairs']and ck['tree_decisions']==2*ck['pixels']and ck['support_sums']==6*ck['pixels']and ck['mismatches']==0
 for arm,t in z['totals'].items():
  matrix=[[sum(w['tables'][arm][i][j]for w in tab.values())for j in range(3)]for i in range(3)];total=sum(sum(r)for r in matrix);right=sum(matrix[i][i]for i in range(3));none=sum(matrix[2]);claimed=sum(r[0]+r[1]for r in matrix);assert t==dict(n=total,own=total-none,none=none,correct=right,correct_owner=right-matrix[2][2],false_owner=none-matrix[2][2],assign=claimed)
 q=z['paired'];M,S=[z['totals'][a]for a in 'MS'];assert sum(q.values())==M['n']and q['S_only']-q['M_only']==S['correct']-M['correct']and s['eval_planned']==z['flow']['planned']
 assert unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(P),pattern='tests.py')).wasSuccessful()
 items={n:h for h,n in [l.split('  ',1)for l in (O/'sha256sums.txt').read_text().splitlines()]};assert set(items)=={f.name for f in O.iterdir()if f.is_file()and f.name not in ('.gitattributes','sha256sums.txt')}and all(hs(O/n)==h for n,h in items.items())
 v=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames,width,height','-of','json',str(O/'OPP01.mp4')]))['streams'][0];assert(v['width'],v['height'],int(v['nb_read_frames']))==(960,540,200);print('VERIFIED OPP01 / independent scalar and 3x3 matrices / 9 tests / 200 frames')
if __name__=='__main__':main()

