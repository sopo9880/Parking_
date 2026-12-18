import unittest
from states import decide,transition_status
class Test(unittest.TestCase):
    def test_positive(self):self.assertEqual(decide(True,False),'occupied')
    def test_tie_priority(self):self.assertEqual(decide(True,True),'occupied')
    def test_unknown(self):self.assertEqual(decide(False,False),'withhold')
    def test_clear(self):self.assertEqual(decide(False,True),'clear')
    def test_trans(self):self.assertEqual(transition_status(1),'transition')
    def test_steady(self):self.assertEqual(transition_status(0),'stable')
    def test_invalid(self):
        with self.assertRaises(ValueError):transition_status(2)
    def test_no_label(self):
        with self.assertRaises(ValueError):transition_status(None)
if __name__=='__main__':unittest.main()

