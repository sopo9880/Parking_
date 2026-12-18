# RGD01: diagnose missed same-view pairs

[Protocol](PROTOCOL_ko.md) · [Report](../reports/registration-gap/README.md). Evaluate correspondences first, without camera metadata; source labels are only used to score the controlled pair list. O and S share a fixed coordinate window. I and A require equal minimum point and two-sided support. Natural image agreement is not a measured physical movement. Full local replay uses observe.py then score.py; the public verify.py checks aggregate counts and synthetic geometric unit tests with NumPy/OpenCV/FFmpeg.

