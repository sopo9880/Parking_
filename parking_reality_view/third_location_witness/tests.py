import unittest
from witness import path,adjudicate
class Basic(unittest.TestCase):
    def test_path(self):self.assertEqual(path([(1,2,'A')],[(2,3,'S')],5),{(1,3):(2,2,'AS')})
    def test_disagree(self):self.assertFalse(path([(1,2,'S')],[(1,3,'S')],5))
    def test_none(self):self.assertFalse(path([],[],0))
    def test_cyclic(self):self.assertEqual(path([(1,2,'A')],[(0,3,'S')],3,1),{(1,3):(2,0,'AS')})
    def test_all_affine(self):
        ways=adjudicate({(1,2)},set(),{(1,2):.01},{(1,2):(0,0,'AA')},{})
        self.assertEqual(len(ways['W']),0);self.assertEqual(len(ways['G']),1)
    def test_equal_quota(self):
        ways=adjudicate({(1,2),(2,3)},set(),{(1,2):.2,(2,3):.1},{(1,2):(0,0,'SA')},{})
        self.assertEqual(ways['Q'],[[2,3,-1,-1]]);self.assertEqual(ways['W'],[[1,2,0,0]])
    def test_rescue(self):
        ways=adjudicate({(1,2)},set(),{(1,2):0.1},{(3,4):(0,0,'SS'),(1,4):(0,0,'SA')},{})
        self.assertEqual(ways['E'],[[3,4,0,0]])
    def test_seed_exclusion(self):
        self.assertEqual(adjudicate(set(),{(1,9)},{},{(1,2):(0,0,'SS')},{})['E'],[])
if __name__=='__main__':unittest.main()
