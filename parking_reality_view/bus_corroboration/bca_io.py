from pathlib import Path
import json,sys,os,zipfile
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'class_ledger'));from vcl_io import D as SRC,IMG,LAB,check,sha,dump,buses
S='65018e7d6b63feee07f2666b8f355eb7f3acf3c10df45b20d2d3212af2fdd195';D=Path(os.environ['LOCALAPPDATA'])/'ParkingBusCorroborationBCA01';O=R/'reports/bus-corroboration'
def readsource(c):
 seal=SRC/'sealed.json';assert sha(seal)==S;f=SRC/f'cam-{c}.json';assert sha(f)==json.loads(seal.read_bytes())[str(c)];return [[b for typ,b,m in rows if typ==5] for rows in json.loads(f.read_bytes())]

