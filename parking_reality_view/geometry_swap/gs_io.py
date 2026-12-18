from pathlib import Path
import os,sys,json,zipfile
P=Path(__file__).resolve().parent;R=P.parent;L=Path(os.environ['LOCALAPPDATA']);C=L/'ParkingGeometrySwapGSW01';O=R/'reports/geometry-swap';sys.path.insert(0,str(R/'background_counterfactual'))
from bc_io import IMG,LAB,DET,sha,check,dump,image,asbox,targets
YWEIGHT=Path(os.environ.get('GSW01_WEIGHTS',Path.home()/'OneDrive/Desktop/parking_slot_engine/user_data/autonomous_research/yolo26_detector_comparison_01/weights/yolo26m-seg.pt'));PIN='16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5'

