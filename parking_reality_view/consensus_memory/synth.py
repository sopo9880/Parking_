"""A wholly synthetic mechanics trace. No camera coordinates appear in the public demo."""
import argparse
import json
from pathlib import Path
from memory import Panel
from test_memory import GAP, SINGLE, PAIR

OUTPUT = Path(__file__).resolve().parents[1]/"reports"/"consensus-memory"/"fixture.json"


def trace():
    p = Panel()
    result = []
    for t in range(24):
        severity = 2 if t in (0, 2, 4, 5, 7, 10) else 1 if t in (6, 9, 11, 13) else 0
        a, f = p.push(t, *(GAP, SINGLE, PAIR)[severity])
        result.append([severity, len(a["N"]), len(a["H"])])
    assert [j for j, v in enumerate(result) if v[2] == 2] == list(range(5, 22))
    return result


if __name__ == "__main__":
    opt = argparse.ArgumentParser()
    opt.add_argument("--render", action="store_true")
    if opt.parse_args().render:
        OUTPUT.write_text(json.dumps(trace())+"\n", encoding="utf8", newline="\n")
    assert json.loads(OUTPUT.read_bytes()) == trace()
    print("Synthetic two-region trace: 24 steps verified")
