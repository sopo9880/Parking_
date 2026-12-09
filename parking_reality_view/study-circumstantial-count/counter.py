"""Build circumstantial count event streams from sealed visual observations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

SOURCE_DIGEST = "3fa19b6ac569bf77f8bba4bc9a6230f5192a5032942be2a264f2ce28d7b43497"
JUDGMENT_DIGEST = "e34056d076917198c79c8a6cbe245c46414f5d185a3eea00e42bba75b7944050"

ORIGINS = {"NEW_APPEARANCE", "PREEXISTING_PARKED", "UNCLEAR"}
DESTINATIONS = {"PARKED", "INTERNAL_MOVE", "PASS_THROUGH", "EXIT_CANDIDATE", "UNKNOWN"}


def read_sealed(path, expected_digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected_digest:
        raise ValueError(f"Unexpected evidence file checksum: {path.name}")
    return json.loads(raw)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def decide(row, policy, end_s, conservative):
    candidate = row.get("candidate")
    if candidate is None:
        return 0, "NO_ADMISSIBLE_TERMINAL_ACTION", None

    origin = row["origin"]
    destination = row["destination"]
    action = candidate["action_s"]
    through = candidate["evidence_through_s"]
    kind = candidate["kind"]
    if not 0 <= action <= through <= end_s:
        raise ValueError("Terminal action has invalid observation timestamps")

    if kind == "PARK" and destination == "PARKED":
        if origin != "NEW_APPEARANCE":
            return 0, "PARKING_WITHOUT_NEW_APPEARANCE", None
        wait_s = policy["parking_dwell_s"]
        delta = 1
    elif kind == "EXIT" and destination == "EXIT_CANDIDATE":
        if candidate["continuation_or_repark"]:
            return 0, "OTHER_CAMERA_CONTINUATION_OR_REPARK_NOT_RULED_OUT", None
        existing = origin == "PREEXISTING_PARKED"
        suspected = origin == "UNCLEAR" and candidate["positive_existing_evidence"]
        if not candidate["outbound_aisle"] or not (existing or (suspected and not conservative)):
            return 0, "OUTBOUND_PATH_OR_EXISTING_ORIGIN_UNSUPPORTED", None
        wait_s = policy["exit_look_s"]
        delta = -1
    else:
        raise ValueError("Terminal action does not match the observation destination")

    if through < action + wait_s or not candidate["hold_passed"]:
        return 0, "FOLLOW_UP_INCOMPLETE", None
    if conservative and not candidate["exterior_route"]:
        return 0, "EXTERIOR_FACING_ROUTE_UNSUPPORTED", None
    reason = "NEW_APPEARANCE_THEN_PARKED" if delta == 1 else "EXISTING_OUTBOUND_NO_REAPPEARANCE"
    return delta, reason, through


def observations_to_events(visual, judgments):
    originals = visual["events"]
    reviewed = judgments["rows"]
    old_ids = [item["id"] for item in originals]
    if len(old_ids) != len(set(old_ids)) or [item["id"] for item in reviewed] != old_ids:
        raise ValueError("Judgments must cover the original episodes once and in order")
    policies = judgments["policy"]
    end_s = judgments["recording_end_s"]
    if judgments["seed"] != 18 or min(policies["parking_dwell_s"], policies["exit_look_s"]) <= 0:
        raise ValueError("Invalid run protocol")

    events = {"A": [], "B": [], "C": [], "D": []}
    decisions = []
    for original, row in zip(originals, reviewed, strict=True):
        key = row["id"]
        if row["origin"] not in ORIGINS or row["destination"] not in DESTINATIONS:
            raise ValueError(f"Invalid categories for {key}")
        if row.get("candidate") and row["candidate"]["action_s"] < original["start"]:
            raise ValueError(f"Terminal action before motion began for {key}")
        verified = original["confirmed_external_delta"]
        if verified:
            events["B"].append({"id": key, "delta": verified, "action_s": original["end"],
                                "decision_s": original["end"]})
        results = {}
        for method in ("C", "D"):
            delta, reason, decision = decide(row, policies, end_s, conservative=method == "C")
            results[method] = {"delta": delta, "reason": reason, "decision_s": decision}
            if delta:
                events[method].append({"id": key, "delta": delta, "action_s": row["candidate"]["action_s"],
                                       "decision_s": decision})
        decisions.append({**row, "decisions": results})
    return {"seed": judgments["seed"], "end_s": end_s, "events": events, "decisions": decisions,
            "inputs": {"prior_work_sha256": SOURCE_DIGEST, "visual_judgment_sha256": JUDGMENT_DIGEST}}


def count_series(seed, events, times, *, retrospective=False):
    timestamp = "action_s" if retrospective else "decision_s"
    ordered = sorted(events, key=lambda event: event[timestamp])
    if len({event["id"] for event in ordered}) != len(ordered):
        raise ValueError("Repeated event ID")
    if any(e["delta"] not in {-1, 1} or e["action_s"] > e["decision_s"] for e in ordered):
        raise ValueError("Invalid delta or decision before observation")
    count = seed
    index = 0
    values = []
    for t in times:
        while index < len(ordered) and ordered[index][timestamp] <= t:
            count += ordered[index]["delta"]
            if count < 0:
                raise ValueError("Negative count after an event")
            index += 1
        values.append(count)
    return values


def build(prior, judgments):
    return observations_to_events(read_sealed(prior, SOURCE_DIGEST), read_sealed(judgments, JUDGMENT_DIGEST))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "judgments", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    save(args.output, build(args.prior, args.judgments))
