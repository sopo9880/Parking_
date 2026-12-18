import unittest
from revisit import sample,window,iou,keep
class Test(unittest.TestCase):
    def test_bound(self):self.assertEqual(window((0,0,1,1),(720,1280)),(0,0,128,96))
    def test_right(self):self.assertEqual(window((1278,718,1280,720),(720,1280)),(1152,624,1280,720))
    def test_larger(self):self.assertEqual(window((0,0,1280,720),(720,1280)),(0,0,1280,720))
    def test_select(self):self.assertEqual(sample(list(range(5)),'c','g',1),sample(list(reversed(range(5))),'c','g',1));self.assertEqual(len(sample(range(5),'c','g',1)),2)
    def test_iou(self):self.assertEqual(iou([0,0,10,10],[0,0,5,10]),.5)
    def test_both(self):self.assertEqual(keep(True,True),{'D':False,'F':True,'R':False})
    def test_new(self):self.assertTrue(all(keep(False,True).values()))
    def test_none(self):self.assertEqual(keep(False,False),{'D':False,'F':False,'R':True})
if __name__=='__main__':unittest.main()

