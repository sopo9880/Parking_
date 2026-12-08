"""Targeted regression checks for map causality and functional associations."""
import tempfile
import unittest
from pathlib import Path


from deliver83 import obj
from evaluate83 import occupy
from incremental83 import reconcile
from space83 import route,slot_clusters,tracks,visits


def row(t,identity,xy):
    x,y=xy
    return {"frame":t,"input":[{"id":identity,"box":[x-14,y-18,x+14,y],"class":2,"confidence":.9}]}


class MapTests(unittest.TestCase):
    def test_sustained_single_visit_produces_one_candidate(self):
        data=[row(t,"same",(180+(t%4)*.2,120)) for t in range(130)]
        a=visits(tracks(data))
        self.assertEqual(len(a),1)
        self.assertEqual(len(slot_clusters(a,{"lane_nodes":[]},"DBSCAN")),1)

    def test_transient_vehicle_is_not_parked(self):
        data=[row(t,"same",(90+t*3,120)) for t in range(95)]
        source=tracks(data)
        self.assertFalse(visits(source))
        graph,heat,repeated,_=route(source)
        self.assertGreater(heat.max(),0)
        self.assertFalse(repeated.any())
        self.assertFalse(graph["directed_lane_edges"])

    def test_initialization_does_not_see_later_vehicle(self):
        initial=[row(t,"A",(150,100)) for t in range(160)]
        tail=[row(t,"B",(330,208)) for t in range(160,320)]
        a=visits(tracks(initial))
        b=visits(tracks([r for r in initial+tail if r["frame"]<160]))
        self.assertEqual(a,b)
        self.assertEqual(len(b),1)

    def test_one_vehicle_cannot_claim_two_candidates(self):
        slots={"slots":[{"id":i,"center":[150+i*5,124],"box_width":30} for i in range(2)]}
        result=occupy(slots,{"observed":[{"id":1,"contact":[151,124],"motion":"PARKED"}],"estimated":[]})
        self.assertEqual([x["state"] for x in result],["OBSERVED_OCCUPIED","UNKNOWN"])
        passing=occupy(slots,{"observed":[{"id":1,"contact":[151,124],"motion":"MOVING"}],"estimated":[]})
        self.assertTrue(all(x["state"]=="UNKNOWN" for x in passing))

    def test_incremental_proposal_needs_new_resolved_track(self):
        slot={"center":[30,40],"vehicle_bbox_proxy":[15,20,45,40],"source_visits":[{"id":"x"}],"dwell_seconds":45}
        prior=reconcile([],[],[slot],[],600)
        self.assertEqual(prior[0]["status"],"PENDING_EVIDENCE")
        repeated=reconcile([],[],[slot],prior,900)
        self.assertEqual(repeated[0]["status"],"PENDING_EVIDENCE")
        proposal=reconcile([],[],[{**slot,"source_visits":[{"id":"y"}]}],prior,900)
        self.assertEqual(proposal[0]["status"],"SHADOW_PROPOSAL")

    def test_obj_faces_only_reference_declared_vertices(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/"model.obj"
            obj(target,{"floor":[[0,0,15,15]],"wall":[[0,0,15,15]],"column":[],"road":[],"parking":[]})
            declared=0
            for line in target.read_text().splitlines():
                if line.startswith("v "):
                    declared+=1
                elif line.startswith("f "):
                    self.assertLessEqual(max(map(int,line.split()[1:])),declared)


if __name__=="__main__":
    unittest.main()
