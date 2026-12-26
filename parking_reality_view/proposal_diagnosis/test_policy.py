"""Toy array tests, no human labels and no video required."""
from unittest import TestCase,main
import tempfile
from pathlib import Path
from unittest.mock import patch
import supply as io
from supply import vm,np
from compare import ARMS,policy,representatives,sets
from rules import decide
from stages import diag_bins


def packs(coords,conf=.8):
    b,m=[],[]
    for x,y,w,h in coords:
        b.append([x,y,x+w,y+h,conf,2])
        m.append(vm.pack(np.ones((h,w),np.uint8),(x,y)))
    return dict(b=b,m=m)


def scenario(a,c,t,mask=None):
    h,w=200,280
    p=dict(SN=packs(a),SE=packs(c),X=packs(c),H=packs(c))
    q=decide(p,(h,w))
    tv=packs(t)
    tv['conditioned']=packs(a+c if mask is None else mask)['m']
    r=policy(p,q,tv,(h,w))
    return sets(p,q,dict(T=tv,N=tv,result=r)),r


class Group(TestCase):
    L=(60,45,80,50)
    R=(62,45,80,50)
    S=(100,45,45,50)
    T=(60,45,40,50)
    E=(0,180,5,5)

    def test_blank(self):
        v,d=scenario([],[],[])
        self.assertEqual(set(v),set(ARMS))
        self.assertFalse(any(val['b']for val in v.values()))

    def test_box_condition_alone_cannot_remove(self):
        v,d=scenario([self.L,self.R],[self.L],[])
        self.assertEqual(len(v['R']['b']),2)
        self.assertEqual(len(v['V']['b']),1)

    def test_second_mask_disagrees(self):
        v,d=scenario([self.L,self.R],[self.L],[self.R],[self.T,self.S,self.L])
        self.assertEqual(len(v['R']['b']),2)

    def test_both_support_removal(self):
        v,d=scenario([self.L,self.R],[self.L],[self.R])
        self.assertEqual(len(v['R']['b']),1)
        self.assertEqual(d['idx']['R'],[0])
        self.assertEqual(len(v['J']['b']),1)

    def test_retains_higher_confidence(self):
        a={'pairs':[[0,1,[0,1,1],True,'representative',0]]}
        left,_=representatives(a,[.3,.8],np.ones((2,1)),np.zeros((1,1)),np.ones((2,2)))
        self.assertEqual(left,[1])

    def test_no_cascade(self):
        v,_=scenario([self.L,self.R,self.L],[self.L],[self.L])
        self.assertEqual(len(v['R']['b']),3)

    def test_existing_support_for_two(self):
        v,_=scenario([self.L,self.R],[self.S,self.T],[self.L])
        self.assertEqual(len(v['R']['b']),2)

    def test_independent_support_for_two(self):
        v,d=scenario([self.L,self.R],[self.L],[self.T,self.S])
        self.assertEqual(len(v['R']['b']),2)
        self.assertEqual(d['representatives'][0][2],2)

    def test_crop_added_once(self):
        v,_=scenario([self.L],[self.L],[self.R,self.E,self.E])
        for k in 'JK':
            self.assertEqual(len(v[k]['b']),2)

    def test_missing_all(self):
        v,_=scenario([],[],[self.E])
        self.assertEqual(len(v['J']['b']),1)

    def test_no_cue(self):
        v,_=scenario([self.L],[self.L],[(181,112,44,32)])
        self.assertEqual(len(v['J']['b']),1)

    def test_separate_cameras_identical_policy(self):
        rows=[[self.L,self.R],[self.L],[self.L,self.E]]
        self.assertEqual(scenario(*rows),scenario(*rows))

    def test_more_candidates_than_refs(self):
        t=(60,45,39,50)
        v,r=scenario([self.L],[t,self.S],[t,self.S])
        self.assertEqual(len(r['extra']),2)
        self.assertEqual(len(v['J']['b']),1)
        self.assertEqual(len(r['idx']['K']),len(v['S']['b']))

    def test_box_half_does_not_enter_prior_B(self):
        v,r=scenario([self.L],[self.T,self.S],[self.T,self.S])
        self.assertEqual([k[0] for k in r['extra']],[2])


class Steps(TestCase):
    def test_stages_are_disjoint(self):
        from collections import Counter
        b=np.array([[10*i,0,10*i+8,8]for i in range(7)],float)
        mask=np.zeros((2,7))
        mask[0,:2]=1.
        box=np.zeros((2,7))
        box[0,2]=1
        reg=b[3:4]
        proposals=np.c_[b[4:6],[.9,.1]]
        c=Counter()
        diag_bins(c,b,{0},mask,box,dict(raw=io.encode(reg),rpn=io.encode(proposals)))
        for k in 'matched assignment mask_shape output_filter regression class_score proposal'.split():
            self.assertEqual(c[k],1)
        self.assertEqual(c['n'],7)

    def test_archive(self):
        a=np.arange(30,dtype=np.float32).reshape(-1,5)
        self.assertTrue(np.array_equal(io.decode(io.encode(a),5),a))

    def test_empty_archive(self):
        a=np.empty((0,4),dtype=float)
        self.assertEqual(io.decode(io.encode(a)).shape,(0,4))

    def test_nonfinite(self):
        with self.assertRaises(AssertionError):
            io.encode([[float('nan')]])

    def test_checkpoint_with_tamper(self):
        with tempfile.TemporaryDirectory() as t,patch.object(io,'FOLDER',Path(t)):
            rows=[dict(i=i)for i in range(16)]
            io.put('R',0,'test',rows)
            self.assertEqual(io.read_block('R',0,'test'),rows)
            with self.assertRaises(AssertionError):
                io.read_block('R',0,'other')
            with self.assertRaises(AssertionError):
                io.put('R',0,'test',rows)
            io.block('R',0)[0].write_bytes(b'invalid')
            with self.assertRaises(ValueError):
                io.read_block('R',0,'test')


if __name__=='__main__':
    main()
