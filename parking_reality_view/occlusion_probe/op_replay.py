"""Read-only archive verifier for a checkout with a different Git line-ending policy.

Old tracked files in the originating worktree used a mixed final line terminator.
Reconstruct those bytes *in memory*, requiring an exact match against the original
seal. Never edit historical sources, training data, inference code, or any seal.
"""
from hashlib import sha256
from op_inputs import ROOT, OUT, SIZES, config, restore, read

NAMES = {"direct", "settings_local", "capture", "scale_predict", "pklot"}


def original(text, name):
    if name not in NAMES:
        raise ValueError("Not a historical detector dependency")
    lf = text.replace(b"\r\n", b"\n")
    if not lf.endswith(b"\n") or b"\r" in lf:
        raise ValueError("Not a permitted text representation")
    if name == "direct":
        return lf.replace(b"\n", b"\r\n")
    return lf[:-1]+b"\r\n"


def load_checked(subject, current):
    seal, payload = OUT/(subject+".seal.json"), OUT/(subject+".json")
    recorded = read(seal)["config"]
    files = [payload]
    versions = [(current["code"], recorded["code"], "parking_detector/"+n+".py", n)
                for n in ("direct","settings_local","capture")]
    if subject=="transfer":
        files.append(OUT/"hold.json")
        versions.extend([(current,recorded,"pklot","pklot"),(current,recorded,"ref","scale_predict")])
    for actual,expected,key,name in versions:
        if actual[key] != expected[key]:
            p=ROOT/"parking_detector"/(name+".py")
            actual[key] = sha256(original(p.read_bytes(),name)).hexdigest()
    # Every field, including the original SHA-256 bytes, must pass the unchanged verifier.
    if not restore(seal,files,current):
        raise FileNotFoundError("Missing model outputs")
    rows=read(payload)
    assert len(rows)==(144 if subject=="transfer" else SIZES[subject])
    return rows


def sealed(subject):
    return load_checked(subject,config(subject))


def frozen():
    from op_transfer import cfg
    return load_checked("transfer",cfg())
