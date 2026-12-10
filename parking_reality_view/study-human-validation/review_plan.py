"""Build a review plan without changing the frozen catalog or answer database."""
from collections import Counter, defaultdict
import csv
import json
import re
import subprocess

from inventory import git, read, sha

SEALED = "work-three-view-sealed.json"
BIDIRECTIONAL = "event-ledger-sealed.json"
FOCUS_QUESTIONS = ("identity", "origin", "global_loss", "reappearance", "parking_action")
SLOT_VALUES = {"OCCUPIED": "차량 있음", "EMPTY": "차량 없음", "OCCLUDED": "가림"}
STATUS = ("required", "optional", "reusable", "unobservable")
TARGET_HINTS = (
    "좌상 후방 · 밝은 해치백", "좌상 우측 · 검은 세단",
    "좌상 우측 · 밝은 세단", "좌상 뒤편 · 은색 승합차",
    "좌하 후방 · 어두운 세단", "좌하 우측과 우하 좌측 사이 주차열의 차체 일부",
    "하단 두 화면 · 움직이는 차체", "좌하 원경 · 밝은 차체",
    "좌하 원거리 · 횡단하는 차체", "우하 뒤편 · 밝은 세단",
    "좌상 원경 · 밝은 차체", "좌상 좌측 기둥 부근 · 가까운 밝은 차체",
    "좌상 좌측 · 가까운 차체", "좌하 먼 좌측 기둥 부근 · 세단",
    "하단 CCTV · SUV", "은색 세단", "좌상 후방 · 밝은 차체",
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def basename(link):
    return link["source"].replace("\\", "/").rsplit("/", 1)[-1]


def evidence(path, row, value, **scope):
    return {"source": path.name, "sha256": sha(path), "row": row, "value": value,
            "origin": "archived_human", **scope}


def archived_answers(legacy, cases):
    done = defaultdict(list)
    try:
        slot_config = json.loads(git("show", "origin/research/human-slot-review:slots.json"))
    except (OSError, ValueError, subprocess.CalledProcessError):
        slot_config = []
    slots = slot_config.get("slots", slot_config) if isinstance(slot_config, dict) else slot_config
    if isinstance(slots, dict):
        slots = list(slots.values())
    local_to_global = {s.get("local_id"): s.get("global_id") for s in slots if isinstance(s, dict)}
    approved = {}
    for t in (0, 900):
        path = legacy / "human_review" / "verified" / f"human_{t:04}.csv"
        audit = path.with_suffix(".audit.json")
        if not (path.is_file() and audit.is_file()):
            continue
        certification = read(audit)
        scope = certification.get("provenance", {})
        if (certification.get("status") != "human_review_complete" or
            certification.get("source") != "operator_review" or scope.get("time_sec") != t):
            continue
        reviewed = set(certification["reviewed_slot_ids"])
        for i, row in enumerate(rows(path), 2):
            slot, value = row["global_slot_id"], SLOT_VALUES.get(row["initial_state"])
            if slot in reviewed and value and float(row["time_sec"]) == t:
                approved[t, slot] = evidence(path, i, value, slot=slot, time=t,
                                             video_sha256=scope["video_sha256"])
    new_slot = legacy / "new_slot_human_gt_01"
    finish = new_slot / "VERIFIED_COMPLETION_MANIFEST.json"
    evaluation = new_slot / "NEW_SLOT_OCCUPANCY_EVALUATION.csv"
    verified_rows = {}
    if finish.is_file() and evaluation.is_file() and sha(evaluation) == read(finish)["key_results"].get(evaluation.name):
        for i, row in enumerate(rows(evaluation), 2):
            value = SLOT_VALUES.get(row["truth"])
            if value and row["status"] == "EVALUATED_DEVELOPMENT_DATA":
                verified_rows[row["case"], row["local_id"], float(row["GT_PTS"])] = evidence(
                    evaluation, i, value, slot=row["local_id"], time=float(row["GT_PTS"]), frame=row["GT_frame"])
    for case in cases.values():
        if "occupancy" not in case["questions"]:
            continue
        for link in case["links"]:
            if link["study"] == "origin/research/human-slot-review" and basename(link) == "slots.json":
                match = approved.get((link["exact_time"], local_to_global.get(link.get("target_refs"))))
            elif basename(link) == "VERIFIED_FIELD_TIMESTAMP_DIAGNOSIS.csv":
                prior = link.get("prior") or {}
                match = verified_rows.get((prior.get("case"), prior.get("local_id"), link["exact_time"]))
            else:
                match = None
            if match and match not in done[case["id"], "occupancy"]:
                done[case["id"], "occupancy"].append(match)
    return {key: values for key, values in done.items() if len({r["value"] for r in values}) == 1}


class ReviewPlan:
    def __init__(self, root, legacy, cases, history):
        self.cases = cases
        self.history_fields = sum(sum(k != "timestamp" and v != "" for k, v in row.items()) for row in history.values())
        self.history_samples = len(history)
        self.reused = archived_answers(legacy, cases)
        self.focus = {}
        self.refs = defaultdict(list)
        self.related = {}
        self.aliases = {}
        folder = root / "ParkingMovingCount" / "simultaneous-review"
        original = folder / SEALED
        followup = folder / "bidirectional" / BIDIRECTIONAL
        if not original.is_file():
            self.build_aliases()
            return
        source = read(original)
        records = {r["id"]: r for r in source["records"]}
        continuation = read(followup) if followup.is_file() else {}
        follow = continuation.get("episodes", [])
        by_index = {i:r["case"] for i,r in enumerate(follow) if r["case"] in records and
                    r["visual_start_s"] == records[r["case"]]["first_s"] and
                    r["visual_end_s"] == records[r["case"]]["end_s"]}
        canonical = {}
        for case in cases.values():
            for link in case["links"]:
                if basename(link) == SEALED and link["row"] in records:
                    canonical[link["row"]] = case["id"]
        follow_hash = sha(followup) if follow else None
        for index, event in by_index.items():
            if event in canonical:
                self.refs[canonical[event]].append({
                    "study": "three-camera-bidirectional", "commit": continuation.get("base_commit"),
                    "source": BIDIRECTIONAL, "row": f"episodes/{index}", "source_sha256": follow_hash,
                    "match": "same archived event identifier and both temporal endpoints",
                })
        for case in cases.values():
            matches = set()
            for link in case["links"]:
                if basename(link) != BIDIRECTIONAL:
                    continue
                locator = re.match(r"episodes/(\d+)(?:/|$)", link["row"])
                if locator and (event := by_index.get(int(locator[1]))) in canonical:
                    matches.add(canonical[event])
            if len(matches) == 1 and case["id"] not in canonical.values():
                self.related[case["id"]] = matches.pop()
        for order, (event, key) in enumerate(sorted(canonical.items(), key=lambda item: records[item[0]]["first_s"]), 1):
            row = records[event]
            ordinal = int(event[1:])-1 if re.fullmatch(r"M\d{2}",event) else -1
            hint = TARGET_HINTS[ordinal] if 0 <= ordinal < len(TARGET_HINTS) else ""
            self.focus[key] = {"number": order, "start": row["first_s"], "end": row["end_s"], "hint": hint,
                               "anchors": sorted({row["first_s"], row["end_s"], *(row.get("witness") or [])})}
        self.boundary_unverified = source.get("physical_scope_verified") is False
        self.build_aliases()

    def build_aliases(self):
        groups = defaultdict(list)
        for key, case in self.cases.items():
            if key in self.focus:
                continue
            marks = tuple(sorted({(m["camera"],m["at"],tuple(m["box"])) for m in case["targets"]}))
            subjects = tuple(sorted({json.dumps(l["target_refs"],sort_keys=True) for l in case["links"] if l.get("target_refs")}))
            if not marks or not subjects:
                continue
            for q in case["questions"]:
                if q=="facility" or (q in ("identity","tracking") and len(marks)<2):
                    continue
                signature=(q,case["time"],case["start"],case["end"],marks,subjects)
                groups[signature].append((key,q))
        for members in groups.values():
            if len(members)<2:
                continue
            canonical=min(members,key=lambda item:(item not in self.reused,-self.cases[item[0]]["priority"],item[0]))
            for item in members:
                if item!=canonical:
                    self.aliases[item]=canonical[0]

    boundary_unverified = False

    def questions(self, key):
        return list(dict.fromkeys([*FOCUS_QUESTIONS, *self.cases[key]["questions"]])) if key in self.focus else self.cases[key]["questions"]

    def classification(self, key, saved):
        own = saved.get(key, {})
        source_key = self.related.get(key)
        source = saved.get(source_key, {})
        result = {}
        for q in self.questions(key):
            if q == "facility" and self.boundary_unverified:
                result[q] = "unobservable"
            elif own.get("status") == "completed" and q in own.get("answer", {}):
                result[q] = "reusable"
            elif (key,q) in self.reused or (q == "origin" and source.get("status") == "completed" and q in source.get("answer", {})):
                result[q] = "reusable"
            elif (key,q) in self.aliases:
                result[q] = "reusable"
            elif key in self.focus and q in FOCUS_QUESTIONS:
                result[q] = "required"
            else:
                result[q] = "optional"
        return result

    def visible(self, key, saved, focus):
        classes = self.classification(key, saved)
        own = saved.get(key, {}).get("answer", {})
        pool = FOCUS_QUESTIONS if focus and key in self.focus else self.questions(key)
        return [q for q in pool if classes[q] in ("required", "optional") or (classes[q]=="reusable" and q in own)]

    def counts(self, saved):
        counts = Counter({k:0 for k in STATUS})
        for key in self.cases:
            counts.update(self.classification(key, saved).values())
        return {"questions": dict(counts), "focus_events": len(self.focus),
                "historical_count_samples": self.history_samples,
                "historical_count_fields": self.history_fields,
                "archive_human_question_links": len(self.reused),
                "focus_events_with_followup_refs": len(self.refs),
                "linked_case_aliases": len(self.related),
                "duplicate_question_links": len(self.aliases)}

    def resolution(self, key, saved):
        prior_key = self.related.get(key)
        result = {}
        for q, state in self.classification(key, saved).items():
            if q in saved.get(key, {}).get("answer", {}):
                continue
            if state == "unobservable":
                result[q] = {"state": state, "value": None, "origin": "video_scope_limit",
                             "reason": "physical boundary could not be validated in the three-camera record"}
            elif state == "reusable":
                archive = self.reused.get((key,q))
                if archive:
                    result[q] = {"state": state, "evidence": archive}
                elif target := self.aliases.get((key,q)):
                    current=saved.get(target,{})
                    assessed=current.get("status")=="completed" and q in current.get("answer",{})
                    result[q]={"state":"linked_answer" if assessed or (target,q) in self.reused else "linked_pending",
                               "case_id":target,"question":q,"origin":"exact_observation_question_link"}
                    if (target,q) in self.reused:
                        result[q]["evidence"]=self.reused[target,q]
                    elif assessed:
                        result[q]["value"]=current["answer"][q]
                elif prior_key:
                    result[q] = {"state": state, "origin": "existing_human_submission", "case_id": prior_key,
                                 "value": saved[prior_key]["answer"][q], "evidence": self.refs[prior_key]}
        return result

    def export(self, saved):
        return {
            "cohort": "reused_development_video",
            "summary": self.counts(saved),
            "items": [{"case_id": key, "event": self.focus.get(key), "question_states": self.classification(key, saved),
                       "resolution": self.resolution(key, saved), "related_event_case_id": self.related.get(key),
                       "shared_event_research_refs": self.refs.get(key, []),
                       "research_refs": [{k:v for k,v in ref.items() if k != "prior"} for ref in case["links"]]}
                      for key, case in self.cases.items()],
        }
