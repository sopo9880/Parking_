from pathlib import Path
import os,json,sys
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/paired-zoom-routing';C=Path(os.environ['LOCALAPPDATA'])/'ParkingPairedZoomRoutingPZR01'
sys.path[:0]=[str(R/'map_free_arrival'),str(R/'zoom_witness_cap')];from resources import PIN,source,data_for,all_images,read,sha,dump,inzone,np,cv2,Counter
from math_change import boxes,match,visual
from witness import cores,screened,undo
from evaluate import vehicle_truth,gtboxes
FIX={'pucpr':1,'ufpr04':2}

