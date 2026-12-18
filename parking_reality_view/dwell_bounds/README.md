# IDB01 | Sparse snapshots and duration bounds

[Preregistered protocol](PROTOCOL_ko.md) · [Results](../reports/dwell-bounds/README.md). This is an upper-bound diagnostic with ideal input state, planar metric coordinates and known same-track association. An output interval is conditional on continuous low speed between samples. It is not a parking receipt or verified length of stay.

Local authorized replay: freeze.py, then score.py against the existing DLP numeric archive. Public aggregate-only replay with Python/NumPy and FFmpeg: verify.py. The hidden out-and-back test shows why identical positions and stop flags do not guarantee continuity.

