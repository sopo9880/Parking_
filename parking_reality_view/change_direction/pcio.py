from pathlib import Path
import os,sys,json
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'independent_crop'));import ic_io as ic
from direction import *
D=Path(os.environ['LOCALAPPDATA'])/'ParkingChangeDirectionPCD01';O=R/'reports/change-direction';plan=D.parent/'ParkingNaturalVacancyPairsNVP01/pairs.json';dump=ic.dump;sha=ic.sha
def setup():
 assert sha(plan)=='e27ed725d0b68621858b794a7096809a341e6a299c5c45c3fbdce6a7b04ddb51';return json.loads(plan.read_bytes()),ic.backing()[0]

