"""Small synthetic interface regressions: local boxes only, never reference labels."""
import unittest
from engine import Panel,joint,CAPABILITIES
def row(x=20,y=30):return [x,y,x+16,y+12,.9,2]
H=(120,180)
class TestObserver(unittest.TestCase):
    def test_missing(self):
        e=Panel();o=e.step(0,None,H);self.assertEqual((o['state'],o['detections']),('unknown',None))
    def test_empty(self):self.assertIsNone(Panel().step(0,[],H)['detections'])
    def test_timestamp(self):
        e=Panel();e.step(1,[row()],H);self.assertEqual(e.step(.5,[row()],H)['cause'],'order')
        self.assertEqual(e.step(1,[row()],H)['cause'],'order')
    def test_late_recovery(self):
        e=Panel();self.assertEqual(e.step(1,[row()],H,arrived=4)['cause'],'late');self.assertEqual(e.step(2,[row()],H)['state'],'observed')
    def test_gap_resumption(self):
        e=Panel();k=e.step(0,[row()],H)['tracks'][0][0];e.step(.5,None,H);self.assertEqual(e.step(1,[row()],H)['tracks'][0][0],k)
        self.assertEqual(e.stats['relinks'],1)
    def test_quiet_memory(self):
        e=Panel();e.step(0,[row(),row(70)],H);o=e.step(.5,[row()],H);self.assertEqual(o['detections'],1);self.assertEqual(sorted(z[1] for z in o['tracks']),['estimated','observed'])
    def test_expiry(self):
        e=Panel();k=e.step(0,[row()],H)['tracks'][0][0];self.assertNotEqual(k,e.step(4,[row()],H)['tracks'][0][0])
    def test_grid(self):
        e=Panel()
        for i in range(10):e.step(i*.5,[row()],H)
        self.assertEqual(e.summary()['repeat_stop_cells'],0);self.assertEqual(e.summary()['route_cells'],0)
        for i in range(18,28):e.step(i*.5,[row()],H)
        self.assertEqual(e.summary()['repeat_stop_cells'],1);self.assertEqual(e.summary()['unknown_cells'],191)
    def test_route(self):
        e=Panel()
        for i in range(18):e.step(i*.5,[row(20+3*i)],H)
        self.assertGreater(e.summary()['route_cells'],0);self.assertEqual(e.summary()['repeat_stop_cells'],0)
    def test_count(self):
        e=Panel()
        for i,n in enumerate((1,2,1,2,3)):self.assertEqual(e.step(i*.5,[row(20+40*j) for j in range(n)],H)['detections'],n)
    def test_isolation(self):
        e=Panel();f=Panel();e.step(5,[row()],H);self.assertEqual(f.step(0,[row()],H)['state'],'observed')
    def test_joint(self):
        o=['observed']*3;self.assertEqual(joint([1,1,1],o),'observed');self.assertEqual(joint([1,1,2],o),'unknown');self.assertEqual(joint([1,1,1],o[:2]+['unknown']),'unknown');self.assertEqual(joint([1,1],o),'unknown')
    def test_invalid(self):
        with self.assertRaises(ValueError):Panel().step(0,[[1,2,1,1,.5,2]],H)
    def test_guarded(self):self.assertEqual(CAPABILITIES['cross_camera_identity'],'disabled');self.assertEqual(CAPABILITIES['facility_unique_count'],'unverified')
if __name__=='__main__':unittest.main()

