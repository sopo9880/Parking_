"""Repeat only the first public photograph's crops after a nonempty NMS warmup."""
import os
import numpy as np
import cv2 as cv

from project import LAB, EXPECTED, WEIGHTS, check, decode, panels, write_json
from acquire import load, cnr, detect


def run():
    first = load()[0]
    dataset, key, raw, before = next(cnr())
    assert (dataset, key) == (first['dataset'], first['key'])
    cv.setNumThreads(2)
    views, layout = panels(decode(raw), dataset+'/'+key)
    assert [list(q) for q in layout] == first['layout']
    os.environ['YOLO_CONFIG_DIR'] = str(LAB/'yolo')
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    import ultralytics
    model = ultralytics.YOLO(str(check(WEIGHTS, EXPECTED)))
    for _ in range(4):
        detect(model, np.zeros((750, 1000, 3), np.uint8), False)
    # Force registration of the torchvision op before testing any real observations.
    from torchvision.ops import nms
    nms(torch.tensor([[1., 1., 3., 3.]], device=0), torch.tensor([.7], device=0), .60)
    new = [detect(model, im, False) for im in views]
    equal = [np.array_equal(np.array(x).reshape(-1, 6), y)
             for x, (y, _) in zip(first['crops'], new, strict=True)]
    hot = [detect(model, im, False) for im in views]
    hot_equal = [np.array_equal(np.array(x).reshape(-1, 6), y)
                 for x, (y, _) in zip(first['crops'], hot, strict=True)]
    result = dict(original_ms=first['timings'], replay_ms=[t for _, t in new],
                  hot_ms=[t for _, t in hot], identical_hot=hot_equal,
                  identical_coordinates_scores_and_labels=equal,
                  counts=[len(x) for x in first['crops']])
    write_json(LAB/'startup-hot.json', result)
    print(result)
    if not all(equal+hot_equal):
        raise ValueError('First frame mismatch, do not silently overwrite the original')


if __name__ == '__main__':
    run()
