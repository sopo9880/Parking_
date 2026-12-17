"""Only public numerical inputs. The ground-truth map is a separate explicit request."""
import argparse, urllib.request
from config_at import FRESH, OUT, MAP_URL, MAP_PIN, digest, store, need
import sources


def fetch():
    sources.REPORT=OUT
    sources.get(False,FRESH,2)


def map_reference():
    path=store()/'parking_map.yml'
    if not path.exists():
        urllib.request.urlretrieve(MAP_URL,path)
    need(digest(path)==MAP_PIN,'map source or bytes changed')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('part',choices=['data','map'])
    if p.parse_args().part=='data':
        fetch()
    else:
        map_reference()
