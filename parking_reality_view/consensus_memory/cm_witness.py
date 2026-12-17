"""Post-primary, selective current-frame corroboration. No label access or web calls."""
from hashlib import sha256
from time import perf_counter

from vault import OUT, STORE, check, read, code, sha, ready, dump, verify, load
from perturb import pictures, variants, pixel_id
from direct import RFDirect

C960 = "0fc1464c78745ab0de962aee88cc2bc03cb38790c2319ea23c759f552137c45f"


def run():
    ref = read(check(STORE/"predictions/C960-public-seal.json", C960))
    cfg = dict(code=code("cm_witness.py", "DIAGNOSTIC_ko.md", "perturb.py"),
               model=ref["config"]["model"], parent=C960,
               sources={n:sha(OUT/(n+".seal.json")) for n in ("selection", "cm_noise")})
    if ready("witness", cfg):
        print("Selective RF already verified")
        return
    selection, observed = load("selection"), load("cm_noise")
    import torch
    torch.set_num_threads(2)
    values = []
    digest = sha256()
    calls = 0
    with torch.inference_mode():
        model = RFDirect("C960")
        assert model.spec == cfg["model"]
        start = perf_counter()
        for m, q, src in zip(selection, observed, pictures(selection), strict=True):
            assert m["key"] == q["key"] and m["source"] == q["source"]
            now = []
            for view, raw in zip(variants(src), q["steps"], strict=True):
                digest.update(pixel_id(view).encode())
                if raw["H"]:
                    assert q["group"] == "case"
                    now.append(model([view], False)[0])
                    calls += 1
                else:
                    now.append(None)
            values.append(now)
        seconds = round(perf_counter()-start, 3)
    assert calls == 357
    assert digest.hexdigest() == verify("noise_B_NMS")["pixels"]
    dump("witness", cfg, values, calls=calls, seconds=seconds, pixels=digest.hexdigest())
    print("RF current observations sealed:", calls, "seconds", seconds)


if __name__ == "__main__":
    run()
