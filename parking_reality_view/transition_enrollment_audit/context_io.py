from pathlib import Path
import os,json,sys
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/transition-enrollment-audit';C=Path(os.environ['LOCALAPPDATA'])/'ParkingTransitionEnrollmentTEA01'
sys.path.insert(0,str(R/'natural_vacancy_pairs'));from common import all_images,inputs,picture_list,sha,dump,read,at,prep,decide,observe,corroborate,feature,np,cv2
from anchor_data import data_for
from shape_key import canonical,area,pick_control
from collections import defaultdict,Counter
PRE=Path(os.environ['LOCALAPPDATA'])/'ParkingNaturalVacancyPairsNVP01/pairs.json'
def ident(*v):return sha(('TEA01|'+str(v)).encode())
def classes(info):
    out={};dups=set();zone,anns=info
    for row in anns:
        q=canonical(row['segmentation'][0])
        if not q or area(q)<=0:continue
        if q in out:dups.add(q)
        out[q]=int(row['category_id'])
    return {q:c for q,c in out.items() if q not in dups}
def rois(q):return [v for pt in q for v in pt]

