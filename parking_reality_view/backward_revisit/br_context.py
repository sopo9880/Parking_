from pathlib import Path
import sys,os,json
P=Path(__file__).resolve().parent;R=P.parent;O=R/'reports/backward-revisit';C=Path(os.environ['LOCALAPPDATA'])/'ParkingBackwardRevisitBRV01'
sys.path.insert(0,str(R/'paired_zoom_routing'));from pz_context import PIN,source,data_for,all_images,read,sha,dump,boxes,match,vehicle_truth,gtboxes,inzone,np,cv2,Counter
PRE=Path(os.environ['LOCALAPPDATA'])/'ParkingPairedZoomRoutingPZR01/pack.json'
def prior():
    assert sha(PRE.read_bytes())=='8a64d24bc7b08d3a112cb410e61c8f67058feb81b41f550bd1d379c5ce430077';return json.loads(PRE.read_bytes())['cohorts']
def allbox(st,z,field):return np.vstack([boxes(st[1][field]),boxes(z['extra'][str(z['T'])][1])])

