import unittest,numpy as np
from routing import texture,route
class Test(unittest.TestCase):
    def setUp(self):self.g=np.zeros((180,320),np.uint8)
    def with_texture(self,k):
        a=self.g.copy();y=(k//2)*90+8;x=(k%2)*160+8;a[y:y+32,x:x+32:4]=255;return a
    def test_flat(self):self.assertEqual(route(self.g,self.g)[0],0)
    def test_q0(self):self.assertEqual(route(self.g,self.with_texture(0))[0],0)
    def test_q1(self):self.assertEqual(route(self.g,self.with_texture(1))[0],1)
    def test_q2(self):self.assertEqual(route(self.g,self.with_texture(2))[0],2)
    def test_q3(self):self.assertEqual(route(self.g,self.with_texture(3))[0],3)
    def test_uniform_light(self):self.assertTrue(np.allclose(route(self.g,self.g+30)[1],0))
    def test_same(self):
        a=self.with_texture(1);self.assertTrue(np.allclose(route(a,a)[1],0))
    def test_dimensions(self):self.assertEqual(texture(np.zeros((720,1280),np.uint8)).shape,(180,320))
if __name__=='__main__':unittest.main()

