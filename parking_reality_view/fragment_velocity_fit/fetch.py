from pathlib import Path
import csv,os,json,hashlib,io,requests
S=Path(os.environ['LOCALAPPDATA'])/'ParkingFragmentVelocityFit01'
START={'lankershim':1118935680200,'i-80':1113433135300,'us-101':1118846979700}
URL='https://data.transportation.gov/resource/8ect-6jqj.csv'
def digest(b):return hashlib.sha256(b).hexdigest()
def windows():
 for site,t in START.items():
    for w,off in enumerate((180,420,660)):
       lo=((t+999)//1000+off)*1000;yield site,w,lo
def get():
 S.mkdir(exist_ok=True);m=requests.get('https://data.transportation.gov/api/views/8ect-6jqj',timeout=45);m.raise_for_status();m=m.json();assert m['id']=='8ect-6jqj' and m['licenseId']=='CC_30_BY_SA' and m['provenance']=='official';cols=['vehicle_id','global_time','global_x','global_y'];pins=[]
 for site,w,lo in windows():
    fn=S/f'{site}_{w}.csv';parts=[]
    if not fn.exists():
       for k in range(2):
          p={'$select':','.join(cols),'$where':f"location='{site}' and v_class=2 and global_time between {lo+30000*k} and {lo+30000*(k+1)-1} and global_time % 200 = 0",'$order':'global_time,vehicle_id,global_x,global_y','$limit':'50000'};r=requests.get(URL,params=p,timeout=(15,100));r.raise_for_status();lines=r.content.decode('utf-8-sig').splitlines();assert list(next(csv.reader(lines[:1])))==cols and len(lines)-1<50000;parts+=lines if k==0 else lines[1:]
       data=('\n'.join(parts)+'\n').encode();fn.write_bytes(data)
    else:data=fn.read_bytes()
    n=len(data.splitlines())-1;assert n>0;pins.append(dict(site=site,window=w,start_ms=lo,rows=n,sha256=digest(data)));print(site,w,n,flush=True)
 b=(json.dumps(dict(dataset=m['id'],license=m['licenseId'],windows=pins),sort_keys=True,separators=(',',':'))+'\n').encode();f=S/'sources.json'
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
if __name__=='__main__':get()
