"""Test temporal sampling and warps independently of video or weights."""
import unittest
from temporal import Window,merge
import torch


class Chronology(unittest.TestCase):
    def test_diagnostic_times_are_not_history(self):
        q=Window()
        for i in range(5):
            prior=q.before(0,i)
            self.assertTrue(all(t<i for t,x,g in prior))
            self.assertLessEqual(len(prior),2)
            q.push(i,i,0,0)
        self.assertEqual([u for u,x,g in q.before(0,4.2)],[3,4])
        q.push(4.2,None,0,0)
        self.assertEqual([u for u,x,g in q.before(0,5)],[3,4])
        self.assertEqual(q.before(1,0),[])
        with self.assertRaises(AssertionError):q.before(1,0)

    def test_weight_and_batch(self):
        now=torch.zeros((3,2,6,4))
        past=now.clone()
        past[0]=3
        past[1]=6
        x=merge([now],[[past],[now]],torch.zeros((6,12,8,2)))[0]
        torch.testing.assert_close(x,past/3)
        torch.testing.assert_close(merge([now],[[past],[now]])[0],x)

    def test_backward_flow_sign_and_border(self):
        a=torch.ones((1,2,4,8))
        b=torch.arange(8).repeat(1,2,4,1).float()
        d=torch.zeros((1,8,16,2))
        d[:,:,:,0]=2
        z=merge([a],[[b]],d)[0]
        torch.testing.assert_close(z[:,:,:,-1],a[:,:,:,-1])
        torch.testing.assert_close(z[:,:,:,:-1],(a[:,:,:,:-1]+b[:,:,:,1:])/2)
        torch.testing.assert_close(merge([b],[])[0],b)

    def test_history_stays_unmodified(self):
        a=torch.rand((2,3,6,6))
        b=torch.rand_like(a)
        keep=(a.clone(),b.clone())
        merge([a],[[b]],torch.randn((2,12,12,2)))
        torch.testing.assert_close(a,keep[0])
        torch.testing.assert_close(b,keep[1])


if __name__=='__main__':
    unittest.main()
