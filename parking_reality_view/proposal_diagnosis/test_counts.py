"""Tiny geometric controls for post-lock evaluation. No camera pixels, event ledger or target files."""
from unittest import TestCase,main
from collections import Counter,defaultdict
from supply import np,vm,decode,encode
import stages
from compare import ARMS,g
from test_policy import packs


def fake():
    shape=(64,120)
    b=[(0,0,20,24),(80,10,30,50)]
    p=packs(b)
    rect=stages.boxes(p)
    p['rpn']=encode(np.c_[rect,np.array([.8,.7])])
    p['raw']=encode(rect)
    mask=[g.blob(m,shape) for m in p['m']]
    tests={a:p for a in ARMS}
    return shape,tests,rect,mask


def sample():
    hw,model,gt,mask=fake()
    stat=defaultdict(Counter)
    stages_data=stages.groups()
    got=stages.photo(stat,defaultdict(Counter),defaultdict(Counter),stages_data,
                     model,dict(result=dict(representatives=[])),hw,None,gt,mask)
    return stat,got,stages_data


def sim_cut(y,e):
    hw,models,gt,mask=fake()
    mm=stages.groups()
    stats=defaultdict(Counter)
    xy=[]
    for k in mask:
        a=stages.clipped(k,y,e)
        if a.area:
            xy.append((a.x,a.y-y,a.w,a.h))
    p=packs(xy)
    rect=stages.boxes(p)
    p['rpn']=encode(np.c_[rect,np.ones(len(rect))*.8])
    p['raw']=encode(rect)
    cuts={a:p for a in ARMS}
    init={a:{0,1}for a in ARMS}
    stages.clip_stats(stats,mm,cuts,(e-y,120),gt,mask,(y,e),'cut',init)
    stages.validate_stage(mm)
    return stats['N'],mm['cut']['T']


class Counts(TestCase):
    def test_positive(self):
        stat,got,stage=sample()
        self.assertEqual(got['T'],{0,1})
        self.assertEqual(stat['N']['mask75'],2)
        self.assertEqual(stat['N']['small_hit50'],1)
        self.assertEqual(stage['small']['T']['matched'],1)
        self.assertEqual(stage['others']['T']['matched'],1)
        stages.validate_stage(stage)

    def test_top(self):
        stat,b=sim_cut(0,12)
        self.assertEqual((stat['partial'],stat['post50'],b['matched'],b['reachable_rpn']),(1,1,1,1))

    def test_bottom(self):
        stat,b=sim_cut(12,64)
        self.assertEqual((stat['partial'],stat['post50'],b['matched'],b['reachable_rpn']),(1,1,1,1))

    def test_both(self):
        stat,b=sim_cut(10,36)
        self.assertEqual((stat['partial'],stat['post50'],b['matched'],b['reachable_rpn']),(2,2,2,2))

    def test_none(self):
        stat,b=sim_cut(60,64)
        self.assertEqual((stat['partial'],stat['post50'],b['matched']),(0,0,0))

    def test_quarter(self):
        stat,b=sim_cut(0,6)
        self.assertEqual((stat['partial'],stat['post75']),(1,1))

    def test_zone(self):
        hw,p,gt,m=fake()
        out=stages.aligned(p,hw,[10,12,0,0],gt,m)
        self.assertEqual(out['T'][0].tolist(),[0])

    def test_empty_rpn(self):
        c=Counter()
        d=encode(np.empty((0,4)))
        b=np.zeros((0,1))
        stages.diag_bins(c,[[0,0,10,10]],set(),b,b,dict(rpn=d,raw=d))
        self.assertEqual(c['proposal'],1)

    def test_coverage_no_score(self):
        c=Counter()
        d=encode(np.empty((0,4)))
        b=np.zeros((0,1))
        r=encode([[1,1,10,10,.25]])
        stages.diag_bins(c,[[0,0,10,10]],set(),b,b,dict(rpn=r,raw=d))
        self.assertEqual(c['class_score'],1)

    def test_recheck_counts_one_overlapping_pair_once(self):
        from panel_eval import recheck
        from rules import decide
        from compare import policy
        h,w=(240,300)
        a,b=(10,15,90,48),(12,15,90,48)
        p={k:packs([a,b] if k=='SN' else [a])for k in ('SE','SN','H','X')}
        d=decide(p,(h,w))
        t=dict(packs([a]),conditioned=packs([a,b,a])['m'])
        x=dict(T=t,result=policy(p,d,t,(h,w)))
        counts=defaultdict(Counter)
        recheck(counts,p,d,x,(h,w))
        self.assertEqual((counts['all_hot']['n'],counts['all_hot']['removed']),(1,1))
        self.assertEqual(counts['all_hot']['one'],1)


if __name__=='__main__':
    main()
