import unittest,numpy as np
from geometry_check import strong_edges
def ann(l=0,t=0,r=10,b=10,poly=None):
    return {'bbox':[l,t,r-l,b-t],'segmentation':[poly or [l,t,r,t,r,b,l,b]]}
def test(box,anns,zone=None):return strong_edges(np.asarray(box,float).reshape(-1,4),anns,zone).tolist()
class Test(unittest.TestCase):
    def test_empty(self):self.assertEqual(test([[0,0,10,10]],[]),[[True,False,False,False]])
    def test_at_threshold(self):self.assertEqual(test([[0,0,10,10]],[ann(5,0,10,10)])[0],[True,True,True,True])
    def test_below(self):self.assertFalse(test([[0,0,10,10]],[ann(5.1,0,10,10)])[0][1])
    def test_not_in_silhouette(self):self.assertEqual(test([[0,0,10,10]],[ann(poly=[0,0,3,0,3,3])])[0],[True,True,False,False])
    def test_roi(self):self.assertEqual(test([[0,0,10,10]],[ann()],[0,0,3,3])[0],[False,False,False,False])
    def test_shared(self):self.assertFalse(any(v[3] for v in test([[0,0,10,10]]*2,[ann()])))
    def test_two(self):self.assertFalse(test([[0,0,10,10]],[ann(),ann()])[0][3])
    def test_isolated(self):self.assertTrue(all(v[3] for v in test([[0,0,10,10],[12,0,22,10]],[ann(),ann(12,0,22,10)])))
if __name__=='__main__':unittest.main()

