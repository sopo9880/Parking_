"""No CCTV, labels, model weights or network needed."""
from settings_local import HERE,np
from scale_score import mask,gates
from mechanism import category
from adapt_scale import zoom
import ast
import unittest


class ScaleControls(unittest.TestCase):
    def test_one_center_in_two_regions_counted_once(self):
        regions=np.array([[2.,2.,7.,7.],[3.,3.,5.,5.]])
        objects=np.array([[0,0,4,4],[2,2,6,6],[6,6,8,8],[0,0,1,1]])
        expected=np.array([False,False,True,True])
        np.testing.assert_array_equal(mask(objects,regions),expected)
        self.assertTrue(mask(objects,regions[:0]).all())
        self.assertEqual(len(mask(objects[:0],regions)),0)

    def test_error_category(self):
        self.assertEqual(category(.099),'no_nearby_output')
        self.assertEqual(category(.10),'overlap_below_half')
        self.assertEqual(category(.5),'assignment_conflict')

    def test_input_crop_never_needs_an_annotated_held_out_frame(self):
        rect=[0,40,1280,680]
        info=dict(boxes=[[0,40,10,45],[70,70,97,128],[567,678,1254,700]],rect=rect)
        changed=0
        for k in range(200):
            a=zoom(info,0,k)
            x,y,w,h=a['rect']
            self.assertEqual(zoom(info,0,k),a)
            self.assertTrue(0<=x<x+w<=1280 and 40<=y<y+h<=720)
            changed+=int(rect!=a['rect'])
        self.assertGreater(changed,0)
        self.assertLess(changed,200)

    def test_large_and_small_preservation_independent_of_overall(self):
        groups={k:{} for k in ['cnr','ndis','pk_camera','epfl']}
        for ds in groups:
            for m in 'AGHI':
                g=m!='A'
                groups[ds][m]=dict(mae=.8 if g else 1.,precision=.96,small_n=10,small_tp=8 if g else 7,
                        f1=.95 if g else .91,blind_recovered=1,lost=0,small_recall=.8 if g else .7,large_recall=.81)
        groups['cnr']['H']['large_recall']=.78
        groups['ndis']['I']['small_recall']=.70
        groups['epfl']['G']['mae']=1.11
        result=gates(groups)
        self.assertTrue(result['G']['preserves_scale'])
        self.assertFalse(result['G']['portable'])
        self.assertTrue(result['I']['detection'])
        self.assertFalse(result['I']['preserves_scale'])
        self.assertFalse(result['H']['preserves_scale'])

    def test_no_annotation_reader_in_new_predictors(self):
        for name in ('adapt_scale','scale_predict','scale_freeze'):
            tree=ast.parse((HERE/(name+'.py')).read_text('utf8'))
            imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
            self.assertFalse(set(imports)&{'history','points','detector_score','transfer_score','scale_score',
                                           'annotations','parking_refs','mechanism'})
            for item in ('sample_ground_truth.csv','annotations/','field-counts-private','public-result'):
                self.assertNotIn(item,ast.unparse(tree))


if __name__=='__main__':
    unittest.main()
