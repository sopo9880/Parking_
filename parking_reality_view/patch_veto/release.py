"""Build checksums only for these two explicit study folders. No copying private material."""
from utils import *
names1={'.gitattributes','PROTOCOL_ko.md','freeze.py','score.py','core.py','audit.py','demo.py','test_core.py','utils.py','release.py'}
names2={'.gitattributes','README.md','validation.md','aggregate.json','summary.csv','public_histogram.csv','PVT01.mp4','diagram.png','sha256sums.txt'}
def main():
    rows=[]
    for folder,allow in [(HERE,names1),(OUT,names2)]:
        have={p.name for p in folder.iterdir() if p.name!='sha256sums.txt'}
        assert have==allow-{'sha256sums.txt'},(have^allow)
        for name in sorted(have):
            p=folder/name;assert p.is_file() and not p.is_symlink()
            rows.append(sha(p)+'  '+p.relative_to(HERE.parents[1]).as_posix())
    (OUT/'sha256sums.txt').write_bytes(('\n'.join(rows)+'\n').encode())
if __name__=='__main__':main()
