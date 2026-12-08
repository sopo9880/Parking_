"""Run the immutable R81 source with only the audited velocity coefficient substituted."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import platform

import numpy as np

SOURCE = Path(__file__).resolve().parents[1]/"study81"/"lifecycle.py"
OLD = "v.speed=v.speed*.5+delta*.5 if age<=STEP else v.speed*.6"


def bind(root, alpha):
    before = SOURCE.read_bytes()
    source = before.decode("utf-8").replace("\r\n","\n")
    if source.count(OLD)!=1:
        raise RuntimeError("Unexpected R81 velocity expression")
    issued = SOURCE.with_name("protocol.json")
    registered = json.loads(issued.read_bytes())["motion"]["lowpass_alpha"]
    if alpha!=registered:
        raise RuntimeError(f"Expected preregistered alpha {registered}, got {alpha}")
    patched = source.replace(OLD,"v.speed=v.speed*(1-AUDITED_ALPHA)+delta*AUDITED_ALPHA if age<=STEP else v.speed*.6")
    spec = importlib.util.spec_from_file_location("lifecycle",SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lifecycle"] = module
    module.AUDITED_ALPHA = alpha
    exec(compile(patched,str(SOURCE),"exec"),module.__dict__)
    # Test the same implementation and rule with a known one-tick velocity delta.
    unit = module.Lifecycle("F",{"slots":[]},np.zeros((270,480),bool))
    initial={"id":"v","class":2,"box":[10,10,30,23],"contact":[20,23],"polygon":None,"confidence":.9}
    shifted={**initial,"box":[20,10,40,23],"contact":[30,23]}
    unit.step(0,[initial]); result=unit.step(1,[shifted])
    applied=result["observed"][0]["velocity_px_s"][0]/20
    if not np.isclose(applied,alpha):
        raise RuntimeError(f"Velocity preflight: requested {alpha}, observed {applied}")
    (root/"audit-manifest.json").write_text(json.dumps({
        "base":"d7e51a8","original_source_sha256":hashlib.sha256(before).hexdigest(),
        "registered_alpha":registered,"tested_applied_alpha":applied,"archived_applied_alpha":.50,
        "python":sys.version,"platform":platform.platform(),"numpy":np.__version__,
        "reason":"The old observe method used equal literals despite an existing protocol value."
    },indent=2),encoding="utf-8")


def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    bind(a.output,.55)
    import pipeline
    import stress
    import evaluate81
    pipeline.run(SimpleNamespace(r78=a.r78,r79=a.r79,r80=a.r80,detector=a.r81/"detections",output=a.output/"lifecycle"))
    folder=a.output/"stress"
    folder.mkdir()
    stress.synthetic(folder)
    stress.real(SimpleNamespace(lifecycle=a.output/"lifecycle",r80=a.r80),folder)
    evaluate81.comparison(SimpleNamespace(r76=a.r76,monitor=a.monitor,labels=a.labels,
                                      detectors=a.r81/"detections",lifecycle=a.output/"lifecycle",output=a.output/"historical"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("r78","r79","r80","r81","r76","monitor","labels","output"):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
