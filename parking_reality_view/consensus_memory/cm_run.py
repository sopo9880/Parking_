"""Run from a private checkout. New measurements never change the published report."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCORERS = {"field":"cm_field.run()", "external":"cm_public.external()",
           "stress":"cm_public.stress()", "diagnostic":"cm_diagnostic.run()"}


def call(*args):
    subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=HERE, check=True,
                   env={**os.environ, "PYTHONDONTWRITEBYTECODE":"1"})


def run(phase):
    if phase in ("predict", "all"):
        call("-m", "unittest", "test_memory")
        call("perturb.py")
        call("cm_predict.py")
    if phase in ("supplement", "all"):
        call("cm_witness.py")
    if phase in ("score", "all"):
        # Legacy evaluation scripts have generic module names. Isolate imports.
        for name, fn in SCORERS.items():
            call("-c", f"from vault import OUT,save; import {fn.split('.')[0]}; "
                 f"save(OUT/'{name}.json',{fn},True); print('Scored: {name}')")
    if phase in ("audit", "all"):
        call("cm_audit.py", "field")
        call("cm_audit.py", "epfl", "distinct", "public")
        call("cm_release.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("predict", "supplement", "score", "audit", "all"))
    run(p.parse_args().phase)
