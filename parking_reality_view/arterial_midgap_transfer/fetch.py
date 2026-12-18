from pathlib import Path
import csv,os,json,hashlib,io,time,requests
S=Path(os.environ['LOCALAPPDATA'])/'ParkingExternalNgsimTransfer01'
START={'lankershim':1118935680200,'i-80':1113433135300,'us-101':1118846979700}
URL='https://data.transportation.gov/resource/8ect-6jqj.csv'
def digest(b):return hashlib.sha256(b).hexdigest()
def windows():
 for site,t in START.items():
    for w,off in enumerate((60,300,540)):
       lo=((t+999)//1000+off)*1000;yield site,w,lo
def get():
 S.mkdir(exist_ok=True);meta=requests.get('https://data.transportation.gov/api/views/8ect-6jqj',timeout=45);meta.raise_for_status();m=meta.json();assert m['id']=='8ect-6jqj' and m['licenseId']=='CC_30_BY_SA' and m['provenance']=='official'
 cols=['vehicle_id','global_time','global_x','global_y'];pins=[]
 for site,w,lo in windows():
    fn=S/f'{site}_{w}.csv';params={'$select':','.join(cols),'$where':f"location='{site}' and v_class=2 and global_time between {lo} and {lo+59999} and global_time % 1000 = 0",'$order':'global_time,vehicle_id,global_x,global_y','$limit':'50000'}
    if not fn.exists():
       r=requests.get(URL,params=params,timeout=(15,100));r.raise_for_status();content=r.content
    else:content=fn.read_bytes()
    rows=list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'))));assert len(rows)<50000 and (not rows or list(rows[0])==cols)
    if not fn.exists():fn.write_bytes(content)
    ref=dict(site=site,window=w,start_ms=lo,rows=len(rows),sha256=digest(content));pins.append(ref);print(site,w,len(rows),flush=True)
 doc={'dataset':'8ect-6jqj','license':m['licenseId'],'windows':pins};target=S/'sources.json';data=(json.dumps(doc,sort_keys=True,separators=(',',':'))+'\n').encode()
 if target.exists():assert target.read_bytes()==data
 else:target.write_bytes(data)
if __name__=='__main__':get()
