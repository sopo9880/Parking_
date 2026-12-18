from pathlib import Path
import os,sys,json,hashlib,zipfile
import cv2,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/background-counterfactual';L=Path(os.environ['LOCALAPPDATA']);C=L/'ParkingBackgroundCounterfactualBGC01';sys.path.insert(0,str(R/'thumbnail_quota'))
from th_io import IMG,DET,LAB,check,targets,sha,dump
WEIGHT=Path(os.environ.get('BGC01_WEIGHTS',Path.home()/'OneDrive/Desktop/parking_slot_engine/yolov8m.pt'));WPD='5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5'
def image(z,c,i):return cv2.imdecode(np.frombuffer(z.read(f'c{c}/{i:08}.jpg'),np.uint8),cv2.IMREAD_COLOR)
def asbox(v):return np.asarray(v,float).reshape(-1,6)[:,:4]

