"""Evaluation-only identity and prompt controls, with invented observations."""
import unittest
from collections import Counter

import numpy as np

from data import pack
from link import consecutive, propose
from diagnostics import identifiers, judge, point_type, diagnose
from geometry import Patch


class Supplemental(unittest.TestCase):
    def test_grouping(self):
        rows = [dict(source='cnr', key=a) for a in
                ['1/day1/100','2/day1/100','1/day1/105','1/day1/165','2/day1/140','1/day2/170']]
        self.assertEqual(list(consecutive(rows)), [(0,2,5),(2,3,60),(1,4,40)])
        with self.assertRaises(ValueError):
            list(consecutive(rows+rows[5:]))

    def test_unresolved_id(self):
        a = [dict(car_id=x) for x in [1,10,13,13,-1,None]]
        actual = identifiers(a,range(6),{0:0,1:2,2:3,4:4})
        self.assertEqual(actual, ({1,10},{0:1},4))

    def test_association(self):
        old = ({5,8,9},{0:5,1:8,2:9},0)
        now = ({5,8,12},{4:5,5:8,6:12},0)
        stats = judge(old,now,{'B':[(0,4),(1,6),(2,7)],'Y':[(0,5),(1,4)],'C':[(0,4),(1,5)]})
        self.assertEqual([stats[k] for k in ['truth','opportunities','B_right','B_wrong','B_unknown',
                                             'Y_right','Y_wrong','C_right']], [2,2,1,1,1,0,2,2])
        with self.assertRaises(ValueError):
            judge(old,now,{k:[(0,4),(0,5)] for k in 'BYC'})

    def test_mismatched_masks(self):
        z = np.zeros((2, 20, 20), np.uint8)
        z[0, 5:15,:10] = z[1,5:15,10:] = 1
        r = [pack(m) for m in z]
        a = dict(boxes={'Y':[[0,5,10,15],[10,5,20,15]]},masks={'Y':r,'C':r})
        b = dict(boxes=a['boxes'], masks={'Y':r,'C':r[::-1]})
        got = propose(a,b,(20,20))
        self.assertEqual(got['B'],[[0,0],[1,1]])
        self.assertEqual(got['Y'],got['B'])
        self.assertEqual(got['C'],[[0,1],[1,0]])

    def test_categorical_pixels(self):
        own = Patch(3,2,np.ones((6,6),np.uint8))
        c = np.zeros((12,12),np.uint16)
        c[2:8,3:9]+=1
        c[6:10,6:11]+=1
        types = [point_type((i,i),0,[1,1,10,10],[own],c) for i in [0,1,5,7,9]]
        self.assertEqual(types,['outside','unmarked','own','both','other'])

    def test_prompt_lands_where_claimed(self):
        from collections import defaultdict
        m = np.zeros((2,22,42),np.uint8)
        m[0,6:14,4:20] = m[1,6:14,20:36] = 1
        boxes = [[4,6,20,14],[20,6,36,14]]
        row = dict(boxes={'Y':boxes}, masks={k:[pack(mask) for mask in m] for k in 'YSFN'},
                   neg=[0,1],zoom=[0,1])
        refs = dict(zone=None,items=[dict(car_id=x,bbox=[x,6,16,8],
                     segmentation=[[x,6,x+16,6,x+16,14,x,14]]) for x in [4,20]])
        tally = {z:defaultdict(Counter) for z in ('positive','negative')}
        self.assertEqual(diagnose(row, refs, (22,42), tally), ({4,20},{0:4,1:20},0))
        self.assertEqual(tally['positive']['own']['n'],2)
        self.assertEqual(tally['negative']['other']['n'],2)
        self.assertEqual(tally['negative']['other']['gained'],0)


if __name__ == '__main__':
    unittest.main()
