import numpy as np,unittest
from witness import agree,screened,cores,undo,combine,overlap
class Test(unittest.TestCase):
    def test_flip(self):self.assertTrue(np.array_equal(undo([[10,20,20,30]],(0,0,200,200),(4,6,104,106),True),[[84,26,94,36]]))
    def test_core(self):
        z=cores((89,159));self.assertEqual(sum((q[2]-q[0])*(q[3]-q[1]) for q,_ in z),89*159)
    def test_ambiguous(self):self.assertEqual(len(agree([[0,0,10,10],[1,0,11,10]],[[0,0,10,10]])),1)
    def test_screen(self):self.assertEqual(len(screened([[0,0,10,10],[22,20,29,26]],[[0,0,16,16]])),1)
    def test_gate(self):
        x=combine([2,2,2],[9,.5,3.4],[0,2,1],[1,0,2]);self.assertTrue(np.array_equal(x['L'],[2,2,3]));self.assertTrue(np.allclose(x['U'],[2,2,3.4]))
    def test_empty(self):self.assertEqual(overlap([],[]).shape,(0,0));self.assertEqual(agree([],[]),[])
if __name__=='__main__':unittest.main()
