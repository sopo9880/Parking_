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


def isolated():
    """Restore historically hashed terminators only in a disposable, allowlisted tree."""
    import hashlib
    import json
    import tempfile
    from vault import PRIOR, OUT, check, PINS, verify

    for key in ("cm_site", "cm_epfl", "cm_noise", "selection", "noise_B_NMS", "noise_A", "noise_I", "witness"):
        verify(key)  # replay of existing seals only; no new training or detector run
    pin = json.loads(check(PRIOR/"pk.seal.json", PINS["pk"]).read_bytes())["config"]["code"]
    project = HERE.parent
    eligible = {"parking_detector/pklot.py", "parking_detector/scale_predict.py",
                "parking_detector/settings_local.py", "parking_detector/direct.py"}
    assert eligible <= set(pin)
    # These additional public code files are integrity-checked by earlier label readers.
    extra = {
        "parking_detector/PROTOCOL_ko.md":"969ef91c5d1b6296cf640c42849deef1f4ba50ede4a57b40bd73818b7232bb3e",
        "vehicle_evidence/PROTOCOL_ko.md":"1962e41c541ae292add76c869560b39650a91e6e5929d18ba4c153919eab8069",
        "vehicle_evidence/fuse.py":"6bd56e826ec3dc54fa409d33e57ebf7ac94bf83385a3f540632c02f935ec44af",
        "vehicle_evidence/inputs.py":"39eb2cb44926b494c06d876eb930d8f879bc60522435d4ef098f55a3090fa23b",
        "vehicle_evidence/predict.py":"8d00c9e28383ef359c1ce675e915f14b9f742446af1c8c9d850d86464867a9b3",
        "vehicle_evidence/registration.py":"d277a4fb5e180ea4fa06c7ee40f0f1afe38167fc1b8225773e2a3fddc2043d8a",
    }
    eligible.update(extra)
    pin.update(extra)
    selected = [project.parent/"sample_ground_truth.csv", project/"reports/clock-geometry/metrics/instance.json",
                project/"parking_detector/PROTOCOL_ko.md", project/"vehicle_evidence/PROTOCOL_ko.md",
                project/"study-partial-count/native.py"]
    for sub in ("consensus_memory", "visibility_rescue", "evidence_bridge", "parking_detector",
                "clock_geometry", "position_preservation", "overlap_evidence",
                "temporal_overlap", "vehicle_evidence", "view_witness"):
        selected.extend((project/sub).glob("*.py"))
    selected += [project/"visibility_rescue"/n for n in ("PROTOCOL_ko.md", "SUPPLEMENT_ko.md")]
    selected += [HERE/n for n in ("PROTOCOL_ko.md", "DIAGNOSTIC_ko.md")]
    selected += [project/"reports"/"consensus-memory"/n for n in ("metrics.json", "audit.json")]
    changes = 0
    with tempfile.TemporaryDirectory(prefix="cm01-replay-", dir=OUT) as tmp:
        checkout = Path(tmp)
        assert checkout.resolve().parent == OUT and not checkout.resolve().is_relative_to(project.parent)
        for source in selected:
            assert not source.is_symlink() and source.resolve().is_relative_to(project.parent)
            target = checkout/source.relative_to(project.parent)
            target.parent.mkdir(exist_ok=True, parents=True)
            raw = source.read_bytes()
            if source.is_relative_to(project):
                f = source.relative_to(project).as_posix()
                if f in eligible:
                    lf = raw.replace(b"\r\n", b"\n")
                    assert lf.endswith(b"\n")
                    variants = {raw, lf, lf.replace(b"\n", b"\r\n"), lf[:-1]+b"\r\n"}
                    exact, = [v for v in variants if hashlib.sha256(v).hexdigest() == pin[f]]
                    assert exact.replace(b"\r\n", b"\n") == lf
                    changes += int(raw != exact)
                    raw = exact
            target.write_bytes(raw)
        print("Isolated replay: historical line endings restored in", changes, "files", flush=True)
        entry = checkout/project.name/HERE.name/"cm_run.py"
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(entry), "all"], cwd=entry.parent, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("predict", "supplement", "score", "audit", "all", "isolated"))
    phase = p.parse_args().phase
    isolated() if phase == "isolated" else run(phase)
