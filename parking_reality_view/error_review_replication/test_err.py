import unittest
from err_stats import p95,calc
class ReviewAudit(unittest.TestCase):
 def test_p95_equal(self):self.assertEqual(p95({0:19,8:1}),0)
 def test_p95_ceil(self):self.assertEqual(p95({0:18,8:2}),8)
 def test_hist_keys(self):self.assertEqual(p95({'0':1,'12':19}),12)
 def test_tied(self):self.assertEqual(p95({2:12}),2)
 def test_combined(self):
    d={'groups':{str(i):{a:dict(ap=.10 if a=='F' else .20,errors=12,hits=2 if a=='F' else 4) for a in 'FTE'} for i in range(10)},'burden':{a:{0:10,1:3}for a in 'FTE'}}
    self.assertTrue(all(calc(d)['criteria']))
 def test_small_error_groups(self):
    d={'groups':{'k':{a:dict(ap=.2,hits=1,errors=2)for a in 'FTE'}},'burden':{a:{1:1}for a in 'FTE'}};self.assertFalse(calc(d)['criteria'][0])
 def test_no_errors_excluded(self):
    d={'groups':{'k':{a:dict(ap=.2,hits=1,errors=2)for a in 'FTE'},'z':{a:dict(ap=None,hits=0,errors=0)for a in 'FTE'}},'burden':{a:{1:1}for a in 'FTE'}};self.assertEqual(calc(d)['macro_ap']['F'],.2)
if __name__=='__main__':unittest.main()
