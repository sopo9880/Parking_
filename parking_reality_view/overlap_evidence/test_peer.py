import unittest
from peer import reason,STAGES


class Peer(unittest.TestCase):
    def test_funnel(self):
        refs={2:{1:1},3:{1:1}}
        z={2:set(),3:set()}
        good={2:{1},3:set()}
        self.assertEqual([reason(1,*r) for r in [
           ({2:{}},z,True,set()),({2:{1:0}},z,True,set()),(refs,z,True,set()),
           (refs,good,False,set()),(refs,good,True,set()),(refs,good,True,{3}),
           (refs,good,True,{2})]],list(STAGES))

    def test_appearance_on_wrong_view_insufficient(self):
        self.assertEqual(reason(8,{1:{8:0},2:{8:1}},{1:{8},2:set()},True,{1}),STAGES[2])
