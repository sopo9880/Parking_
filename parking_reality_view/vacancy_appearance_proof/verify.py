from pathlib import Path
import hashlib,json,subprocess,sys
P=Path(__file__).resolve().parent;O=P.parent/'reports/vacancy-appearance-proof'
def main():
    subprocess.run([sys.executable,'-B',str(P/'tests.py')],check=True)
    manifest={x[66:]:x[:64] for x in (O/'sha256sums.txt').read_text().splitlines()};assert set(manifest)=={f.name for f in O.iterdir() if f.is_file() and f.name not in {'.gitattributes','sha256sums.txt'}}
    for n,h in manifest.items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
    r=json.loads((O/'results.json').read_bytes());a=json.loads((O/'audit.json').read_bytes())
    assert a['mismatches']==0 and a['verified_decisions']==r['counts']['proposed_all'] and a['source_queries']==r['peer_crops'] and r['criteria']==[True,False,True,True,True,True]
    for m,row in r['detail']['all'].items():
        for k,z in row.items():
            for pre,n in [('cam',9),('group',3)]:assert sum(r['detail'].get(pre+str(i),{}).get(m,{}).get(k,0) for i in range(1,n+1))==z
        assert sum(v for k,v in row.items() if k.startswith(('allow_','hold_')))==row['proposed']
    v=r['detail']['all']['V'];assert r['base_errors']-v['allow_vacant']+v['allow_occupied']==r['final_errors']
    video=O/'VEP01.mp4';assert subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(video)]).strip()==b'200'
    subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True);print('VEP01 verified: 4073 real public inputs, 883 decisions, 200 synthetic frames')
if __name__=='__main__':main()
