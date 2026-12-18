import hashlib,json,subprocess,sys
from pathlib import Path
P=Path(__file__).resolve().parent;O=P.parent/'reports/anchor-transfer'
def main():
    subprocess.run([sys.executable,'-B',str(P/'tests.py')],check=True)
    manifest={line[66:]:line[:64] for line in (O/'sha256sums.txt').read_text().splitlines()}
    files={f.name for f in O.iterdir() if f.is_file() and f.name not in {'.gitattributes','sha256sums.txt'}}
    assert set(manifest)==files
    for n,h in manifest.items():assert hashlib.sha256((O/n).read_bytes()).hexdigest()==h
    result=json.loads((O/'results.json').read_bytes());audit=json.loads((O/'audit.json').read_bytes())
    assert len({tuple(p['pair']) for p in result['by_pair']})==36
    for k,num in [('seeds','total_support'),('held','total_held'),('eligible_common','eligible_common')]:
        assert sum(p[k] for p in result['by_pair'])==result[num]
    for m,v in result['totals'].items():
        for k,n in v.items():assert sum(p['methods'][m].get(k,0) for p in result['by_pair'])==n
        assert v['same']+v['wrong']+v['unknown']==v['novel']
    assert result['criteria']==[True,True,True,False,True,True] and audit['mismatches']==0 and audit['prediction_sets']==252
    assert audit['local_correct_also_affine']+audit['local_correct_not_affine']==result['totals']['L']['same']
    video=O/'GAT01.mp4';v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,nb_read_frames','-select_streams','v:0','-of','json',str(video)]))['streams'][0]
    assert [v['width'],v['height'],int(v['nb_read_frames'])]==[960,540,200];subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True)
    print('GAT01 verified',len(files),'public report artifacts; 36 pairs, 252 sets, 200 synthetic frames')
if __name__=='__main__':main()
