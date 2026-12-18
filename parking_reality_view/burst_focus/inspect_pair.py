"""Local only. Reports relative signals, never writes pixels or identifies vehicles."""
import argparse,json,cv2
from burst import prep,predict
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('first');p.add_argument('second');a=p.parse_args();x=cv2.imread(a.first,0);y=cv2.imread(a.second,0)
 if x is None or y is None or x.shape!=y.shape:p.error('need two readable same-size views')
 if (x==y).all():print(json.dumps(dict(status='unresolved',reason='identical inputs do not provide independent evidence')));return
 out,neg=predict(prep(x),prep(y));print(json.dumps(dict(status='experimental',regions=dict(zip(('upper_left','upper_right','lower_left','lower_right'),['suspected_relative_blur' if v else 'unresolved' for v in out['C']])),nonpositive_cross_terms=sum(neg),assumptions='aligned static scene, independent noise; no freshness or sharpness guarantee')))
if __name__=='__main__':main()

