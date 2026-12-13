"""Only anonymous x,y arrays go to the estimator. No truth imports."""
import gzip
import json
from time import perf_counter
import numpy as np
import psutil
import cv2
from layout import train, domains, predict
from storage import ROOT, code, save, sha, private_dir

BLIND = ROOT/'anonymous.json.gz'
OUTPUT = ROOT/'layout-private.json'
FILES = ('layout.py','fit_only.py','storage.py')


def execute(sequences):
    predictions={}
    learn,update=[],[]
    for key,data in sequences.items():
        start=perf_counter()
        models=train(data[0])
        polygons=domains(data[0],models)
        learn.append(perf_counter()-start)
        rows=[]
        for frame in data:
            start=perf_counter()
            rows.append(predict(frame,models,polygons))
            update.append((perf_counter()-start)*1e3)
        predictions[key] = dict(models=models,frames=rows)
        if len(predictions)%10==0:
            print('Predictions',len(predictions), '/',len(sequences),flush=True)
    summary=dict(cases=len(learn),predictions=len(update),fit_seconds=sum(learn),
            update_ms_p50_p95_p99=np.percentile(update,[50,95,99]).tolist(),
            fit_s_p50_p95_p99=np.percentile(learn,[50,95,99]).tolist(),
            process_peak_mib=psutil.Process().memory_info().peak_wset/2**20)
    return predictions,summary


def run():
    private_dir()
    cv2.setNumThreads(1)
    start=perf_counter()
    with gzip.open(BLIND,'rt',encoding='utf8') as f:
        xs=json.load(f)
    pred,log=execute(xs)
    lock=dict(source=sha(BLIND), code=code(*FILES), outputs=save(OUTPUT,pred),
              performance=log, total_seconds=perf_counter()-start)
    save(ROOT/'layout-seal.json',lock)
    print(lock)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
