import unittest,numpy as np
from compare import original,region,compare,match,allowed
def xml(v):
    return ('<parking><space '+v+'><contour><point x="0" y="0"/><point x="10" y="0"/><point x="10" y="10"/><point x="0" y="10"/></contour></space></parking>').encode()
class Test(unittest.TestCase):
    def test_unknown(self):self.assertIsNone(original(xml(''))[0][2])
    def test_zero(self):self.assertEqual(original(xml('occupied="0"'))[0][2],0)
    def test_one(self):self.assertEqual(original(xml('occupied="1"'))[0][2],1)
    def test_area(self):self.assertEqual(original(xml(''))[0][1],4.5)
    def test_inside(self):self.assertTrue(allowed([1,1],[0,0,1,1]))
    def test_outside(self):self.assertFalse(allowed([2,2],[0,0,1,1]))
    def test_restore(self):
        v=compare([[5,5]],[0],original(xml('occupied="0"')),[],None)
        self.assertEqual(v['recovered_vacant'],1);self.assertEqual(v['common'],0)
    def test_empty(self):self.assertEqual(match([],[[0,0]],[2]),{})
if __name__=='__main__':unittest.main()
