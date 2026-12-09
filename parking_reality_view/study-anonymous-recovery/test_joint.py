"""The group linker abstains on ties and never returns an unobserved position."""
import unittest
import numpy as np

from anonymous import Fragments, joint
from evaluate_variants import SETTINGS


class GroupChecks(unittest.TestCase):
    def test_ambiguity_abstains(self):
        self.assertEqual(joint({"x":[(0,.8),(1,.8)],"y":[(0,.8),(1,.8)]},.14),{})

    def test_shadow_competes_with_known_identity(self):
        answers=joint({"known":[(0,.8),(1,.7)],("anonymous",1):[(0,.9)]},.14)
        self.assertEqual(answers,{"known":1,("anonymous",1):0})

    def test_no_box_fabricated_during_gap(self):
        fragments=Fragments(SETTINGS)
        frame=np.random.default_rng(11).integers(40,209,(96,128),dtype=np.uint8)
        one=np.array([[15,14,55,40,.9,2]],float)
        self.assertIn(0,fragments.step(0.,one,frame))
        self.assertEqual(fragments.step(.5,np.empty((0,6)),frame),{})
        self.assertEqual(fragments.step(1.5,np.empty((0,6)),frame),{})
        self.assertEqual(fragments.active,{})


if __name__=="__main__":
    unittest.main()
