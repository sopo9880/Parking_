import unittest,numpy as np
from flow import step,propose,vet
class Tests(unittest.TestCase):
 def setUp(s):s.x=np.array([15,15]);s.p=np.array([[15,13],[13,14],[17,18]],float);s.m=np.tile([3,-2],(3,1));s.g=np.ones((45,50),bool)
 def test_translation(s):s.assertEqual(step(s.x,s.p,s.m),(18,13))
 def test_few(s):s.assertIsNone(step(s.x,s.p[:2],s.m[:2]))
 def test_far(s):s.assertIsNone(step(s.x,s.p+27,s.m))
 def test_incoherence(s):s.assertIsNone(step(s.x,s.p,np.array([[-15,0],[0,0],[15,0]])))
 def test_current(s):s.assertEqual(vet([[12,21],[20,21]],[[12,21]],s.g),[[20,21]])
 def test_abstain(s):s.assertEqual(vet([[12,21],[0,1],[100,2]],[],~s.g),[])
 def test_distinct_arms(s):s.assertEqual(propose([[15,15]],[],s.g,s.p,s.m),{'F':[[18,13]],'Z':[[15,15]],'P':[[15,15]]})
 def test_exact_half(s):
  a=s.g.copy();a[:]=0;a[22:25,9:16]=1;s.assertEqual(vet([[12,21]],[],a),[[12,21]])
if __name__=='__main__':unittest.main()
