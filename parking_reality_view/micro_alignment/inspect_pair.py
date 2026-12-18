import argparse,json,cv2,numpy as np
from burst_base import prep,predict
from align import objective,decide,shift
def inspect(x,y):
 if x is None or y is None or x.shape!=y.shape:raise ValueError('two images of equal size required')
 if np.array_equal(x,y):return dict(status='unresolved',reason='identical input')
 a,b=prep(x),prep(y);v=decide(objective(a,b))['V'];
 if v is None:return dict(status='unresolved',reason='no common well-separated integer shift')
 k,_=predict(a,shift(b,-v[0],-v[1]));return dict(status='experimental',relative_shift_xy=v,regions=dict(zip(('upper_left','upper_right','lower_left','lower_right'),['relative_blur_suspected' if h else 'unresolved' for h in k['C']])),note='no proof of independent exposure, true camera motion or optical focus')
def main():
 p=argparse.ArgumentParser();p.add_argument('first');p.add_argument('second');args=p.parse_args();print(json.dumps(inspect(cv2.imread(args.first,0),cv2.imread(args.second,0))))
if __name__=='__main__':main()

