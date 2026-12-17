"""Checks for the auxiliary endpoint join and explanatory synthetic geometries."""
import unittest
from types import SimpleNamespace
import numpy as np
from sensitivity_lm import selected
from demo_lm import generate
from scene_lm import project
from metric import fit


class Tests(unittest.TestCase):
    def setUp(self):
        x=np.zeros((81,4,2))
        x[0,1:]=np.nan
        x[50::10,:,0]=[[0,0,0,0],[1,1,2,.99],[2,2,4,1.98],[3,3,6,2.97]]
        self.scene=SimpleNamespace(x=x)
        self.t,self.c=np.nonzero(np.isfinite(x[:,:,0]))

    def test_threshold_and_novel(self):
        out=selected(self.scene,self.t,self.c)
        self.assertEqual(out[-1],dict(before=2,tracks=2,opportunities=6,eligible=6))
        np.testing.assert_array_equal(out[4],[1,1,1,2,2,2])

    def test_partial_and_complete_loss(self):
        keep=(self.c!=1)&~((self.c==2)&(self.t==60))
        *_,d,k,summary=selected(self.scene,self.t[keep],self.c[keep])
        self.assertEqual(summary,dict(before=2,tracks=1,opportunities=6,eligible=1))
        self.assertEqual((d.item(),k.item()),(2,2))

    def test_order(self):
        one=selected(self.scene,self.t,self.c)
        two=selected(self.scene,self.t[::-1],self.c[::-1])
        for j in (2,3,4,5):
            np.testing.assert_array_equal(one[j],two[j])

    def test_empty(self):
        z=np.empty(0,dtype=int)
        self.assertEqual(selected(self.scene,z,z)[-1],
                         dict(before=2,tracks=0,opportunities=6,eligible=0))

    def test_animation_case(self):
        one=generate()
        np.testing.assert_allclose(one[1]["lengths"],[8,8],atol=1e-4)
        np.testing.assert_allclose(one[2]["lengths"],[8/1.2,8/1.2],atol=.002)

    def test_projective_limit(self):
        centers=np.array([[x,y] for x in (-8,-2,4,10) for y in (-6,-3,0,3,6)],float)
        body=np.array([[-2.35,-1],[2.35,-1],[2.35,1],[-2.35,1]])
        for tilt in (.022,.035):
            camera=np.array([[23.,2.,0.],[0.,15.,0.],[0.,-tilt,1.]])
            q=project(camera,centers[:,None]+body)
            c=np.median(q.mean(axis=1),axis=0)
            radius=np.max(np.linalg.norm(q-c,axis=2))
            h=np.linalg.inv(camera)
            actual=h[2,1]*radius/(h[2,:2]@c+h[2,2])
            estimated=fit(q)[2,1]*radius
            if tilt==.022:
                self.assertAlmostEqual(actual,estimated,places=5)
            else:
                self.assertGreater(actual,.94)
                self.assertAlmostEqual(estimated,.55,places=5)


if __name__=="__main__":
    unittest.main()
