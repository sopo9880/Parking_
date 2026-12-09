"""Score frozen count decisions against two historical series opened after sealing."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

from counter import count_series, read_sealed, save

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "study-direct-count"))
from score import score

DECISION_DIGEST = "b00c6e0a27b6d63222d3511620aa24b8187ca4c9cd9363ea02603f3b191e5165"
AUTO_DIGEST = "5abf63e9e00f260346084e3f731d27fa1147416f9fda835b60a48c1eb7f7a0b6"
COLUMNS = {"unique": "ground_truth_unique_vehicle_count", "occupied": "ground_truth_occupied_space_count"}


def counted_metrics(truth, values):
    result = score(truth, values, skip_first=True)
    errors = [pred - ref for pred, ref in zip(values[1:], truth[1:], strict=True)]
    observed_change = [b - a for a, b in zip(truth[:-1], truth[1:], strict=True)]
    changes = [b - a for a, b in zip(values[:-1], values[1:], strict=True)]
    result.update({
        "net_predicted_delta": values[-1] - values[0],
        "net_historical_delta": truth[-1] - truth[0],
        "net_delta_error": (values[-1] - values[0]) - (truth[-1] - truth[0]),
        "final_count_error": errors[-1],
        "cumulative_signed_error_vehicle_samples": sum(errors),
        "cumulative_absolute_error_vehicle_samples": sum(map(abs, errors)),
        "wrong_predicted_changes": sum(pred != 0 and pred != ref
                                       for pred, ref in zip(changes, observed_change, strict=True)),
    })
    return result


def match_for_two_targets(scores, method):
    return {
        target: (
            values[method]["mae"] < values["A"]["mae"]
            and values[method]["changed_exact_delta"] > values["A"]["changed_exact_delta"]
            and all(other[method]["mae"] <= other["A"]["mae"] for other in scores.values())
        )
        for target, values in scores.items()
    }


def run(decisions, history, local_series, metrics, auto=None):
    sealed = read_sealed(decisions, DECISION_DIGEST)
    automatic = read_sealed(auto, AUTO_DIGEST) if auto else {}
    times = list(range(0, sealed["end_s"] + 1, 10))
    seed = sealed["seed"]
    with history.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    stamps = [sum(a * b for a, b in zip(map(int, row["timestamp"].split(":")), (60, 1), strict=True)) for row in rows]
    if stamps != times:
        raise ValueError("Historical timestamp grid mismatch")
    truth = {target: [int(row[key]) for row in rows] for target, key in COLUMNS.items()}
    if truth["unique"][0] != seed:
        raise ValueError("Historical first count differs from the externally supplied seed")

    report_scores = {}
    replays = {}
    for label, retrospective in (("decision_time", False), ("retrospective", True)):
        predicted = {method: count_series(seed, events, times, retrospective=retrospective)
                     for method, events in sealed["events"].items()}
        replays[label] = predicted
        report_scores[label] = {
            name: {method: counted_metrics(reference, values) for method, values in predicted.items()}
            for name, reference in truth.items()
        }

    gates = {method: match_for_two_targets(report_scores["decision_time"], method) for method in ("C", "D")}
    auto_predictions = {label: count_series(seed, stage["events"], times)
                        for label, stage in automatic.items()}
    automatic_results = {
        label: {
            "plus": len(stage["events"]),
            "minus": 0,
            "archive_sha256": stage["archive_sha256"],
            "screened_outcomes": stage["screened_outcomes"],
            "decision_timing_s": [{k: v for k, v in e.items() if k != "id"} for e in stage["events"]],
            "scores": {name: counted_metrics(reference, auto_predictions[label])
                       for name, reference in truth.items()},
        } for label, stage in automatic.items()
    }
    save(local_series, {"times_s": times, "truth": truth, "counters": replays, "auto": auto_predictions})
    save(metrics, {
        "input_seals": {**sealed["inputs"], "sealed_decisions_sha256": DECISION_DIGEST},
        "historical_samples": len(times),
        "historical_range": "10-second observations; physical definitions and individual scope events unverified",
        "inference_seed": seed,
        "evaluation_initial_values": {target: values[0] for target, values in truth.items()},
        "origin_totals": dict(Counter(x["origin"] for x in sealed["decisions"])),
        "destination_totals": dict(Counter(x["destination"] for x in sealed["decisions"])),
        "counter_events": {method: {"plus": sum(e["delta"] > 0 for e in events),
                                    "minus": sum(e["delta"] < 0 for e in events)}
                           for method, events in sealed["events"].items()},
        "decision_timing_s": {method: [{k: v for k, v in e.items() if k != "id"} for e in events]
                              for method, events in sealed["events"].items()},
        "scores": report_scores,
        "automation_gate_by_target": gates,
        "automation_gate_pass": any(any(results.values()) for results in gates.values()),
        "automatic_transfer": automatic_results,
        "automatic_decisions_sha256": AUTO_DIGEST if automatic else None,
        "independent_site_event_precision": None,
        "independent_site_event_recall": None,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("decisions", "history", "local_series", "metrics"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--auto", type=Path)
    run(**vars(parser.parse_args()))
