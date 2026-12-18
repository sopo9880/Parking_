import unittest
from design import choose,order,packet
from stats import q,gain
class Test(unittest.TestCase):
    def pools(self):return {k:[(str(i).zfill(3),j*100+i) for i in range(65)] for j,k in enumerate('cdnu')}
    def test_select(self):
        a=choose(self.pools());self.assertEqual(len(a),60);self.assertEqual(a[0],('cdn',[30,130,200]));self.assertEqual(a[1],('cud',[30,330,130]))
    def test_short(self):
        z=self.pools();z['n']=[];self.assertRaises(ValueError,choose,z)
    def test_order(self):
        seq=[order(i,0) for i in range(60)];self.assertTrue(all(sum(v[j]==k for v in seq)==20 for k in 'SRG' for j in range(3)))
    def test_keep(self):self.assertEqual(packet([[1],[2]],[[0,0,0,0,''],[1,1,1,1,'A']])['boxes'],[[2]])
    def test_bad(self):self.assertRaises(ValueError,packet,[[]],[])
    def test_quantiles(self):self.assertAlmostEqual(q([9,1,5],.95),8.6);self.assertEqual(gain(4,3),25)
if __name__=='__main__':unittest.main()
