"""Count reference rows exactly as supplied. Do not edit the official release."""
from collections import Counter

import numpy as np

from project import LAB, EPFL, digest, read_json, write_json
from decisions import STAMP
from rate import public_labels
from fuse import iou


def audit():
    measured = read_json(LAB/'metrics.json')
    assert digest(STAMP)==measured['seal']
    _, labels = public_labels()
    splits = {'before':Counter(), 'scored':Counter()}
    for key, boxes in labels.items():
        camera,k=map(int,key.split('/'))
        assert 0<=camera<6 and 1<=k<=242
        part = splits['before' if k<=121 else 'scored']
        assert np.isfinite(boxes).all() and (boxes[:,2:]>boxes[:,:2]).all()
        pairs = np.tril(iou(boxes,boxes),-1)
        outside = (boxes[:,:2]<0).any(1) | (boxes[:,2:]>[360,288]).any(1)
        part.update(rows=len(boxes),files=1,exact_repeats=len(boxes)-len(np.unique(boxes,axis=0)),
                    overlap_95_pairs=int((pairs>=.95).sum()),extend_past_image=int(outside.sum()))
    assert splits['scored']['rows']==measured['totals']['epfl_all']['A']['reference']
    assert splits['scored']['files']==measured['totals']['epfl_file']['A']['n']
    total = sum(x['rows'] for x in splits.values())
    output = dict(seal=measured['seal'], dataset_page='https://www.epfl.ch/labs/cvlab/data/data-multiclass/',
                  page_car_count=3553, archive_rows=total, difference=total-3553, splits=splits,
                  archive_hash=digest(EPFL/'public'/'multiclass_ground_truth.zip'),cause=None,adjustments=0)
    from project import REPORT
    write_json(REPORT/'references.json',output)
    print(splits)


if __name__=='__main__':
    audit()
