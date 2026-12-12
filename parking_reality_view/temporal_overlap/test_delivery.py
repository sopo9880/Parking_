import unittest
import numpy as np

from epfl_crop import rect
from publish import check
from serve import span,FILES
from trigger_audit import summarize


class DeliveryTests(unittest.TestCase):
    def test_epfl_extent(self):
        for i in range(104):
            x,y,w,h=rect(i)
            self.assertEqual((w,h),(120,86))
            self.assertTrue(0<=x<=360-w and 0<=y<=288-h)
        self.assertEqual(rect(-1),(0,0,360,288))

    def test_publish_blocks_private_files(self):
        check({'rates':{'heldout':3,'hits':2}})
        for v in [{'tracks':[1,2]}, {'x':'/site/image.mp4'}, {'caption':'<video>'},
                  {'rows':list(range(20))},{'data':{'choices':1}}]:
            with self.assertRaises(ValueError):
                check(v)

    def test_byte_ranges(self):
        for header,expected in [('bytes=20-',(20,99)),('bytes=-40',(60,99)),
                                ('bytes=0-100',(0,99)),('bytes=200-300',None),('bytes=-',None),
                                ('bytes=12-8',None),('bytes=0-4,50-60',None)]:
            self.assertEqual(span(header,100),expected)
        self.assertEqual(set(FILES),{'/','/summary','/local','/top_left.mp4','/bottom_left.mp4','/bottom_right.mp4'})

    def test_trigger_denominator(self):
        asked=np.array([1,1,0,1,0],bool)
        has=np.array([0,1,1,1,0],bool)
        hit=np.array([0,1,1,0,0],bool)
        score=summarize(asked,has,hit,np.ones(5,bool))
        self.assertEqual(score['requests'],3)
        self.assertEqual(score['requests_with_motion'],2)
        self.assertEqual(score['hits_in_window'],1)
        self.assertEqual(score['coverage_inside_window'],1/3)
        self.assertIsNone(summarize(asked,has,hit,np.zeros(5,bool))['coverage'])


if __name__=='__main__':unittest.main()
