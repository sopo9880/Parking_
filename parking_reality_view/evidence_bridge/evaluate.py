"""Produce anonymous aggregate JSON or check it against locked offline records."""
from argparse import ArgumentParser
import json
from diagnose import ceiling
from localio import REPORT, save, read, encode, sha, fingerprint
from score_places import score as place_score
from score_series import score as stream_score

TARGET = REPORT / "metrics.json"


def main():
    parser = ArgumentParser()
    parser.add_argument("--publish-aggregates", action="store_true")
    args = parser.parse_args()
    places = place_score()
    series = stream_score()
    result = dict(study="EB01", baseline="cb40e57", protocol="d79d683", prediction="33a4715",
                  followup_protocol="0e690aa", places=places, series=series,
                  diagnostic=ceiling(),
                  evaluation=fingerprint("evaluate.py", "score_places.py", "score_series.py", "diagnose.py"))
    if args.publish_aggregates:
        save(TARGET, result, True)
    assert read(TARGET) == json.loads(encode(result))
    print("Verified metrics", sha(TARGET))
    print("Locations:", places["gates"])
    print("Panels:", encode(series["gates"]["M"]))


if __name__ == "__main__":
    main()
