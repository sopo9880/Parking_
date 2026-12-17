"""VR01 local pipeline. Defaults to read-only seal checks. Public users run check_bundle.py."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def call(*args):
    print("VR01:", *args, flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=HERE, check=True, env=env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="Create missing predictions using existing local assets")
    parser.add_argument("--score", action="store_true", help="Score and verify existing local predictions only")
    parser.add_argument("--export", action="store_true", help="Also write anonymized aggregates; requires --score")
    args = parser.parse_args()
    if args.export and not args.score:
        parser.error("--export requires --score")
    if args.prepare:
        for file in ("fresh", "predict", "low", "probe"):
            call(file + ".py")
        call("-c", "from ambiguity import predict; predict()")
        call("-c", "from aligned import produce; produce()")
    from common import consume
    names = ("A", "I", "B_NMS", "pk", "vr", "low_A", "low_I", "low_B_NMS",
             "probe", "review", "aligned")
    for name in names:
        consume(name)
    print("All local prediction records match their seals", flush=True)
    if args.score:
        call("field.py")
        call("groups.py")
        for dataset in ("pk", "epfl", "static"):
            call("public_eval.py", dataset)
        call("-c", "from ambiguity import evaluate; evaluate()")
        call("review_check.py")
        call("threshold_control.py")
        call("-c", "import sys; sys.path.append('../overlap_evidence'); from aligned import assess; assess()")
        for dataset in ("field", "graph", "pk", "epfl", "static"):
            call("vr_audit.py", dataset)
        if args.export:
            call("export.py")


if __name__ == "__main__":
    main()
