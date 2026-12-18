import unittest
from scheduler import releases,Queue,usable
class Test(unittest.TestCase):
    def test_jitter(self):
        es=releases(5);self.assertEqual(len(es),120);ids=[i for _,c,i in es if c==1];self.assertNotEqual(ids,sorted(ids))
    def test_fifo(self):
        q=Queue('F');q.admit(1,2);q.admit(1,1);self.assertEqual(q.pop(),(1,2));self.assertEqual(q.pop(),(1,1))
    def test_replace(self):
        q=Queue('N');q.admit(0,3);q.admit(0,2);self.assertEqual(q.pop(),(0,2));self.assertEqual(q.drops,1)
    def test_ignore_old(self):
        q=Queue('Q');q.complete(0,3);q.admit(0,2);self.assertIsNone(q.pop());self.assertEqual(q.drops,1)
    def test_old_camera(self):
        q=Queue('A');q.complete(0,5);q.complete(1,1);q.admit(0,8);q.admit(1,7);self.assertEqual(q.pop(),(1,7))
    def test_publish(self):
        self.assertTrue(usable(10,[8,9,8]));self.assertFalse(usable(10,[8,10,10]));self.assertFalse(usable(10,[-1,9,9]))
if __name__=='__main__':unittest.main()
