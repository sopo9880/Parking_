import unittest,copy
from stat_wps import calculate
def data():
 b=[]
 for i in range(3):
    for arm,f,m in [('O',400,4000),('S',80,4200),('D',50,4300)]:b.append(dict(block=i,arm=arm,real_ms=[f,40,20,30,30,20],total_first_ms=m,pre_ms=[] if arm=='O' else [100]))
 return dict(blocks=b,matched=[[True]*6 for i in range(6)])
class Tests(unittest.TestCase):
 def test_good(self):self.assertEqual(calculate(data())['criteria'],[True]*6)
 def test_outputs(self):d=data();d['matched'][2][0]=False;self.assertEqual(calculate(d)['match'],35)
 def test_duplicate(self):d=data();d['blocks'][-1]['block']=1;self.assertRaises(AssertionError,calculate,d)
 def test_total(self):d=data();[r.update(total_first_ms=4401) for r in d['blocks'] if r['arm']=='D'];self.assertFalse(calculate(d)['criteria'][3])
 def test_one_spike(self):d=data();d['blocks'][-1]['real_ms'][0]=101;self.assertFalse(calculate(d)['criteria'][-1]);self.assertEqual(calculate(d)['by']['D']['first'],50)
 def test_warm_not_steady(self):d=data();d['blocks'][0]['real_ms'][0]=1000000;self.assertEqual(calculate(d)['by']['O']['steady'],25)
if __name__=='__main__':unittest.main()

