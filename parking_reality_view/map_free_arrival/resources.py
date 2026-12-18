from pathlib import Path
import os,sys,json
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/map-free-arrival';C=Path(os.environ['LOCALAPPDATA'])/'ParkingMapFreeArrivalMFA01'
sys.path.insert(0,str(R/'natural_vacancy_pairs'));from common import inputs,all_images,read,sha,dump,np,cv2
from anchor_data import data_for
sys.path.insert(0,str(R/'transition_enrollment_audit'));from shape_key import canonical
PIN={'natural':('ParkingNaturalVacancyPairsNVP01','pairs.json','e27ed725d0b68621858b794a7096809a341e6a299c5c45c3fbdce6a7b04ddb51','pred.json','f2d78c0c76c62b91cd9032405c30f0db6f1dd3f3b9393dbc6e44d6c8d0177b67','bb'),'enriched':('ParkingTransitionEnrollmentTEA01','source.json','2a4784c2508956bdf2ebd754d0ff3031ec273fdd8a035ca9a8a921256a08d58c','blind.json','744d22317cdae3c8ca5369d95ae5e9fc220d8faada1cc8fba125bd6298e10f0d','boxes')}
def source(c):
    folder,f,h,b,s,k=PIN[c];d=Path(os.environ['LOCALAPPDATA'])/folder
    assert sha((d/f).read_bytes())==h and sha((d/b).read_bytes())==s
    return json.loads((d/f).read_bytes()),json.loads((d/b).read_bytes())['sites'],k
def inzone(box,zone):
    if zone is None:return True
    l,t,r,b=box;x=(l+r)/2;y=(t+b)/2;return zone[0]<=x<=zone[0]+zone[2] and zone[1]<=y<=zone[1]+zone[3]

