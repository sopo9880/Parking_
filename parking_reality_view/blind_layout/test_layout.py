import unittest
from itertools import combinations
import numpy as np

from layout import project, fit, quads, basis, candidate_sets, match, groups, train, domains, predict
from optics import sample, projection, image


def generated():
    rng = np.random.default_rng(88446)
    x = rng.uniform([60,40],[730,400],(21,2))
    h = np.array([[.84,.04,57],[.05,.91,19],[.00011,-.00012,1.]])
    return x,h,project(h,x)


class TestRegistration(unittest.TestCase):
    def test_general(self):
        x,h,y=generated()
        order=np.random.default_rng(33).permutation(len(x))
        a=fit(x,y[order])
        self.assertEqual(a['reason'],'proposed')
        self.assertEqual(len(a['pairs']),len(x))
        self.assertTrue(all(i==order[j] for i,j in a['pairs']))
        self.assertLess(np.abs(project(np.array(a['matrix']),x)-y).max(),1e-3)

    def test_sparse(self):
        x,h,y=generated()
        self.assertEqual(fit(x[:7],y)['reason'],'insufficient_points')
        self.assertEqual(fit([],[])['reason'],'insufficient_points')
        self.assertEqual(fit(np.column_stack((np.arange(15),np.arange(15))),y)['reason'],'collinear_or_no_quad')

    def test_duplicate_ambiguity(self):
        x,h,y=generated()
        p=np.vstack((x,x[:2]))
        self.assertTrue(all(i not in (0,1,len(x),len(x)+1) for i,j in match(h,p,y)))

    def test_bidirectional(self):
        x,h,y=generated()
        z=match(h,x,y[3:])
        self.assertEqual(z,[[i,i-3] for i in range(3,len(y))])
        self.assertEqual(match(np.linalg.inv(h),y[3:],x),[[j,i] for i,j in z])

    def test_exact_basis(self):
        x,h,y=generated()
        cells=quads(x)[:10]
        self.assertGreater(len(cells),1)
        matrix=basis(y,cells) @ np.linalg.inv(basis(x,cells))
        scores=list(candidate_sets(x,y,matrix,np.linalg.inv(matrix),block=3))
        self.assertEqual(len(scores),len(cells))
        for i,links,loss in scores:
            self.assertEqual(len(links),len(x))
            self.assertLess(loss,1.e-6)
            self.assertTrue(np.allclose(project(matrix[i],x),y))

    def test_domains(self):
        x,h,y=generated()
        frames=[x,y,[]]
        models=train(frames)
        dom=domains(frames,models)
        extended=np.vstack((x,[20,20]))
        q=predict([extended,project(h,extended),[]],models,dom)
        self.assertEqual(len(q['joins']),len(x))
        self.assertEqual(q['raw'],2*len(extended))
        self.assertEqual(q['union'],len(x)+2)

    def test_groups(self):
        self.assertEqual(groups([[[2,5]],[[2,4]],[[5,4]]]),([[[0,2],[1,5],[2,4]]],[]))
        links,blocked=groups([[[2,5]],[],[[5,4]]])
        self.assertEqual((len(links),len(blocked)),(0,1))
        links,blocked=groups([[[2,5]],[[1,4]],[[5,4]]])
        self.assertEqual((len(links),len(blocked)),(0,1))
        links,blocked=groups([[[0,1]],[],[[2,1]]])
        self.assertEqual((len(links),len(blocked)),(2,0))

    def test_order(self):
        x,h,y=generated()
        first=fit(x,y)
        second=fit(x[::-1],y)
        self.assertTrue(np.allclose(first['matrix'],second['matrix']))
        self.assertEqual(first['pairs'],[[len(x)-1-i,j] for i,j in second['pairs']])


class TestSimulation(unittest.TestCase):
    def test_geometry(self):
        x=np.array([[70.,40.,0.],[71.,39.,0.]])
        for c in range(3):
            p=projection(9,c)
            y,depth=image(p,x)
            self.assertTrue(np.allclose(y[0],[432.,243.]))
            self.assertTrue(np.all(depth>0))
            self.assertTrue(np.allclose(y,project(p[:,[0,1,3]],x[:,:2])))

    def test_reproducible(self):
        x=np.array([[70.,40.,0.,4.,2.],[78.,37.,.1,4.,2.]])
        out,refs=sample(3,x,np.random.default_rng(4))
        self.assertEqual((out,refs),sample(3,x,np.random.default_rng(4)))
        self.assertEqual(len(set().union(*refs['disjoint'])),sum(map(len,refs['disjoint'])))
        for a,b in zip(refs['bottom'],refs['visible_center']):
            self.assertEqual(set(a),set(b))
        for v in out.values():
            for c in v:
                for xy in c:
                    self.assertEqual(len(xy),2)


if __name__=='__main__':
    unittest.main()
