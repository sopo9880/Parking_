# DSR01 | Are reported stop spells stable across reference definitions?

[Protocol](PROTOCOL_ko.md) · [Results and diagram](../reports/stop-reference/README.md). study.py reads local public DLP numeric annotations only. All four criteria use the same valid 11-sample windows. Sparse dwell is recalculated separately relative to each criterion, without treating any one as human ground truth. verify.py replays public totals, synthetic tests and the 200-frame diagram using Python, SciPy, NumPy and FFmpeg.

