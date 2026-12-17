"""Check batch-one startup NMS against a warmed detector."""
from records import LAB, original, read, save, need, code, fixed
from common import image
from network import Extractor, initialize
import numpy as np


if __name__ == '__main__':
    initialize()
    det = Extractor()
    first = next(iter(original('train')['frames'].values()))
    x = image(first)[1]
    det(np.zeros_like(x))
    expected = read(fixed(LAB / 'base-train-private.json',
                          read(LAB / 'base-train.json')['private']))[first['pixel']]
    replay = det(x)[1].tolist()
    need(replay == expected, 'first sample affected by startup')
    save('warm.json', dict(code=code('warm.py'), equal=True, batch=1, checked=1))
    print('startup replay exact', flush=True)
