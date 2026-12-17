"""Generate an explicit numeric-only output from the verified aggregates, not raw predictions."""
import argparse
import json
import platform

from ce_io import (np, digest, stage, pin, REPORT)
from check_bundle import arithmetic
import ce_public
import ce_field
import ce_diag
import ce_score
import scipy
import cv2


def build():
    stage("public",ce_public.config())
    stage("field",ce_field.config())
    stage("hold",dict(fit=digest("field"),**ce_field.config()))
    stage("diagnostic",ce_diag.config())
    cfg = dict(inputs={s:digest(s) for s in ("public-score","site-final","diagnostic-score")},
               code=pin(["ce_audit.py"]))
    audit = stage("audit",cfg)
    site = stage("site-final",ce_score.config("site"))
    summary = stage("public-score",ce_score.config("public"))
    aux = stage("diagnostic-score",dict(parent=digest("diagnostic"),config=ce_diag.config()))
    data = dict(site=site,public=summary,diagnostic=aux,audit=audit)
    info = dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                opencv=cv2.__version__)
    seals = {s:digest(s) for s in ("public","field","hold","diagnostic","public-score","site-final",
                                   "diagnostic-score","audit")}
    output = dict(study="CE01",base="d07a895",versions=info,seals=seals,data=data)
    arithmetic(output)
    return json.dumps(output,sort_keys=True,allow_nan=False,indent=2) + "\n"


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    data=build()
    target = REPORT/"metrics.json"
    if cli.parse_args().write:
        target.write_text(data,encoding="utf8",newline="\n")
    assert target.read_bytes()==data.encode()
    print("CE01: public metrics match private numeric summaries")
