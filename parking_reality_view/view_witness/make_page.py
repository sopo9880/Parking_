"""Create a single offline file from a pinned aggregate report, without any video dependency."""
import json
from record import PUBLIC, HERE, read


def render(data):
    keys=('results','site','site-check','place','cross-check','limits')
    blob=json.dumps({k:data[k] for k in keys},ensure_ascii=False,separators=(',',':'),allow_nan=False)
    if '<' in blob or '&' in blob:
        raise ValueError('Unsafe content for inline JSON')
    template=(HERE/'page.html').read_text(encoding='utf8')
    assert template.count('@@METRICS@@')==1
    return template.replace('@@METRICS@@',blob)


if __name__=='__main__':
    path=PUBLIC/'index.html'
    path.write_bytes(render(read(PUBLIC/'metrics.json')).encode('utf8'))
    print('Rendered',path.stat().st_size,'bytes')
