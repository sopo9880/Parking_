# WPS01 | Local process preparation timing

[Protocol](PROTOCOL_ko.md) · [Results and limitations](../reports/warm-shapes/README.md). The release contains no images, per-image predictions, weights or camera details. The diagram is synthetic. The hardware measured was a desktop GPU, not Jetson.

- On a fresh authorized local data setup: prepare.py extracts six known public image crops; study.py <local-GPU-Python> runs nine separate local processes in the registered order. The prepared pixels and individual signatures stay outside Git. Use a fresh study store; do not mix runs from different times or systems. Timing of a first-frame invocation and time from process launch to first result answer different questions.
- Public replay without models or photos: python -B verify.py. Python plus ffmpeg/ffprobe are needed for the video check.

