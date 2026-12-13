"""The stream cannot ingest any count target or camera relationship."""
import unittest
from pathlib import Path
import json
import tempfile

from observe_three import Observation, validate, stream


def sample(t):
    return {'t':t,'by_camera_xyxy':{'1':[[.1,.1,.3,.5]],'2':[],'3':[]}}


class StreamCheck(unittest.TestCase):
    def test_validation(self):
        x=sample(0)
        with self.assertRaises(ValueError):validate(dict(x,labels={}))
        with self.assertRaises(ValueError):validate(dict(x,t=1))
        for bad in ([0,0,.8,1.3],[0,0,0,.25],[0,0,.9,float('nan')],[True,0,1,1],[.1,.2,.3,.4,5]):
            x['by_camera_xyxy']['1']=[bad]
            with self.assertRaises(ValueError):validate(x)

    def test_clock_and_copy(self):
        s=Observation()
        x=sample(0)
        s.step(x)
        x['by_camera_xyxy']['1'][0][0]=.22
        self.assertEqual(s.pending[0]['by_camera_xyxy']['1'][0][0],.1)
        with self.assertRaises(ValueError):s.step(sample(0))
        with self.assertRaises(ValueError):s.step(sample(10))
        gap=sample(5)
        gap['by_camera_xyxy']['2']=None
        with self.assertRaises(ValueError):s.step(gap)

    def test_gate(self):
        s=Observation()
        for t in range(0,3000,5):
            record=s.step(sample(t))
            self.assertNotIn('repeated_positions_xyxy',record)
            self.assertIsNone(record['by_camera']['1']['active_positions'])
        r=s.step(sample(3000))
        self.assertEqual(r['by_camera']['1']['hits'],[[0,0]])
        self.assertEqual(r['by_camera']['3']['active_positions'],0)
        self.assertEqual(r['coobserved_box_sum'],1)
        self.assertIsNone(r['unique_vehicles'])
        r['repeated_positions_xyxy']['1'][0][0]=.5
        x=sample(3010)
        x['by_camera_xyxy']['3']=None
        y=s.step(x)
        self.assertEqual(y['by_camera']['3']['status'],'NO_FRAME')
        self.assertEqual(y['by_camera']['1']['hits'],[[0,0]])
        self.assertIsNone(y['coobserved_box_sum'])
        self.assertEqual(y['skipped_steps'],1)

    def test_new_destination_only(self):
        with tempfile.TemporaryDirectory() as d:
            z=Path(d)/'in.ndjson'
            y=Path(d)/'out.ndjson'
            z.write_text(json.dumps(sample(0)),encoding='utf8')
            stream(z,y)
            self.assertEqual(json.loads(y.read_bytes())['stage'],'collecting')
            with self.assertRaises(FileExistsError):stream(z,y)
            with self.assertRaises(ValueError):stream(z,Path(__file__).with_suffix('.blocked'))
