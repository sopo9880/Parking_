"""Regression checks for stream competition and non-retroactive reconciliation."""
import unittest

from assess import unique_direction_matches
from stream import align, reconcile


class ReleaseTest(unittest.TestCase):
    def test_on_time_assignment_does_not_reuse_one_episode(self):
        work=[{"delta":-1,"t":30},{"delta":-1,"t":30}]
        deliveries=[{"delta":-1,"pixel":28,"delivered":29,"event":"one"},
                    {"delta":-1,"pixel":29,"delivered":30,"event":"one"},
                    {"delta":-1,"pixel":29,"delivered":31,"event":"too late"}]
        self.assertEqual(unique_direction_matches(deliveries,work),1)

    def test_graph_can_distinguish_two_shared_boxes_and_one_conflict(self):
        one=[0,0,20,20,.9,2]
        different=[60,0,80,20,.9,2]
        path=[(0,one),(1,one),(2,one),(3,different)]
        confirmed=[(1,one),(2,one),(3,one)]
        events={"key":{"camera":"a","path":path},"other":{"camera":"b","path":path}}
        self.assertEqual(align(events,{"camera":"a","path":confirmed},2),[("key",2,1)])
        self.assertEqual(reconcile(path,confirmed,True),[(0,one),*confirmed])
        self.assertEqual(path[-1],(3,different))


if __name__=="__main__":
    unittest.main()
