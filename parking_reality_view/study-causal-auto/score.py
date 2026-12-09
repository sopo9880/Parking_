
"""Score a sealed cache replay, without feeding references into the event manager."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean, median

from run import digest, read


def timestamps(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            minutes, seconds = map(int,row["timestamp"].split(":"))
            yield minutes*60+seconds, row


def summarize(predicted, expected, start):
    errors = [p-e for p,e in zip(predicted[start:],expected[start:],strict=True)]
    pred_change = [predicted[i]-predicted[i-1] for i in range(start,len(predicted))]
    truth_change = [expected[i]-expected[i-1] for i in range(start,len(expected))]
    pairs = list(zip(pred_change,truth_change,strict=True))
    return {"samples":len(errors),"mae":mean(map(abs,errors)),"rmse":mean(e**2 for e in errors)**.5,
            "exact":errors.count(0),"exact_fraction":errors.count(0)/len(errors),
            "increase_hits":sum(p>0 and e>0 for p,e in pairs),"increase_reference":sum(e>0 for _,e in pairs),
            "decrease_hits":sum(p<0 and e<0 for p,e in pairs),"decrease_reference":sum(e<0 for _,e in pairs),
            "exact_signed_change":sum(p==e and e!=0 for p,e in pairs),
            "unchanged_false":sum(p!=0 and e==0 for p,e in pairs),
            "max_abs_error":max(map(abs,errors)),"absolute_cumulative_error":sum(map(abs,errors)),
            "signed_cumulative_error":sum(errors),"last_error":errors[-1]}


def score(out, baseline, truth, metrics):
    out = out.resolve()
    run_path = out/"replay.json"
    seal = read(out/"seal.json")
    if digest(run_path) != seal["replay_sha256"]:
        raise ValueError("Inference replay does not match seal")
    run = read(run_path)
    config = run["config"]
    fps = config["fps"]
    if run["last_tick"] != 12300 or run["samples"] != 1230*fps+1:
        raise ValueError("Inference replay is incomplete")
    old = read(baseline)
    if old["positions_tested"] != run["samples"]:
        raise ValueError("Baseline uses different sample count")
    ledger = run["manager"]["ledger"]
    applied = [(item["t"],item["delta"],item["observed_s"]) for item in ledger]
    baseline_items = [(item["decision_s"],item["delta"],item["action_s"]) for item in old["events"]]
    corrections = [(item["reversed_s"],-item["delta"],item["t"])
                   for item in ledger if item["reversed_s"] is not None]
    admitted = [(item["accept_s"],item["delta"],item["observed_s"]) for item in ledger
                if item["accept_s"]<=1230 and
                (item["reversed_s"] is None or item["reversed_s"]>item["accept_s"])]
    admitted_corrections = [(item["reversed_s"],-item["delta"],item["accept_s"]) for item in ledger
                            if item["reversed_s"] is not None and item["reversed_s"]>item["accept_s"]]
    policies = {"A_fixed":([],[]),"B_legacy":(baseline_items,[]),"C_integrated":(applied,[]),
                "D_corrected":(applied,corrections),"D_accepted":(admitted,admitted_corrections)}
    times = list(range(0,1231,10))
    predicted = {key:[18+sum(delta for time,delta,_ in observations+fixes if time<=sec)
                      for sec in times] for key,(observations,fixes) in policies.items()}
    rows = dict(timestamps(truth))
    if sorted(rows) != times:
        raise ValueError("History does not match evaluation times")
    reference = {label:[int(rows[t][field]) for t in times] for label,field in
                 {"unique":"ground_truth_unique_vehicle_count","occupied":"ground_truth_occupied_space_count"}.items()}
    template = read(Path(__file__).with_name("protocol.json"))
    scores = {key:{kind:summarize(track,series,1) for kind,series in reference.items()}
              for key,track in predicted.items()}
    fields = [scores[key]["unique"] for key in ("A_fixed","B_legacy","D_corrected")]
    first, previous, improved = fields
    gate = template["gate_for_5_fps"]
    total_direction = lambda row: row["increase_hits"]+row["decrease_hits"]
    accepted = (all(improved["mae"] <= result["mae"]-gate["min_unique_mae_absolute_improvement_vs_each_baseline"] and
                    improved["rmse"] <= result["rmse"] for result in (first,previous)) and
                total_direction(improved) >= total_direction(previous)+gate["min_direction_improvement_vs_B"])
    execution = {key:run[key] for key in ("samples","resumes","timing_ms","processing_seconds","states")}
    data = {"protocol":template,"replay_sha256":seal["replay_sha256"],"baseline_sha256":digest(baseline),
            "execution":execution,"config":config,"association_count":len(run["manager"]["links"]),
            "correction_reasons":dict(Counter(item["reason"] for item in ledger if item["reason"])),
            "timing":{key:{"proposed_increases":sum(delta>0 for _,delta,_ in obs),
                            "proposed_decreases":sum(delta<0 for _,delta,_ in obs),
                            "median_display_delay_s":median([t-e for t,_,e in obs]) if obs else None,
                            "corrections":len(fixes),
                            "corrected_exposure_s":[t-e for t,_,e in fixes]}
                      for key,(obs,fixes) in policies.items()},
            "scores":scores,"after_map_calibration":{
                key:{kind:summarize(track,series,37) for kind,series in reference.items()}
                for key,track in predicted.items()},
            "numeric_gate_for_5_fps":accepted,
            "physical_facility_event_accuracy":None,
            "posthoc_work_reference":"parking-causal-provisional-full, see report"}
    metrics.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    (out/"score-series-local.json").write_text(json.dumps({"times":times,"predicted":predicted,
                                                         "reference":reference})+"\n",encoding="utf-8")
    for key,row in scores.items():
        print(key,row["unique"],row["occupied"]["mae"],data["timing"][key])
    print("5 FPS numeric gate:",accepted)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for item in ("out","baseline","truth","metrics"):
        cli.add_argument(item,type=Path)
    score(**vars(cli.parse_args()))
