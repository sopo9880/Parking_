"""Produce a deterministic allowlisted manifest and reject anything extra."""
from storage import HERE,REPORT,sha
from pathlib import Path
CODE={'.gitattributes','PROTOCOL_ko.md','predict.py','storage.py','score.py','kernel.py','test_kernel.py','audit.py','describe.py','demo.py','release.py'}
PUBLIC={'.gitattributes','README.md','validation.md','aggregate.json','diagnostics.json','summary.csv','diagram.png','TWW01.mp4','sha256sums.txt'}
def get():
    root=HERE.parents[1]
    assert {x.name for x in HERE.iterdir()}==CODE
    assert {x.name for x in REPORT.iterdir()}|{'sha256sums.txt'}==PUBLIC
    return sorted((p.relative_to(root).as_posix(),sha(p)) for d in (HERE,REPORT) for p in d.iterdir() if p.name!='sha256sums.txt')
if __name__=='__main__':
    hashes=get()
    (REPORT/'sha256sums.txt').write_text(''.join(f'{v}  {n}\n' for n,v in hashes),encoding='utf8',newline='\n')
    print('Release manifest:',len(hashes),'allowlisted files; list excludes itself')

