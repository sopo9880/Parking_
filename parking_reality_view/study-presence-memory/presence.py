"""Separate each move from a conservatively linked presence record."""
from collections import defaultdict

from adjudicate import directional
from observe import shared
from source import normalized


class Presence:
    def __init__(self,cfg,correct=False):
        self.cfg=cfg
        self.correct=correct
        self.entities={}
        self.aliases={}
        self.chain_head={}
        self.trace=[]
        self.ledger=[]
        self.accepted=set()
        self.last_delta={}
        self.voided=set()

    def observe(self,key,evidence,links,end):
        if key in self.aliases:
            entity=self.entities[self.aliases[key]]
            entity["last_observation"]=max(entity["last_observation"],evidence["last_detection"])
            return
        token=evidence["chain"]
        prev=self.chain_head.get(token)
        current=sum(1 for row in links if row["t"]<evidence["motion_first"])
        stable=evidence["before_motion_stationary_s"]>=self.cfg["stationary_support_s"]
        verified=bool(prev and stable and self.last_delta.get(prev[0])!=-1
                      and not any(r["competing"] for r in links[prev[1]:current]))
        if verified:
            pid=prev[0]
            record=self.entities[pid]
            record["episodes"].append(key)
            record["last_observation"]=max(record["last_observation"],evidence["last_detection"])
            state="EXISTENCE_CONTINUES_AFTER_STATIONARY_OBSERVATIONS"
        else:
            pid=key
            state="INITIAL_PRESENT" if stable and evidence["initial_chain"] else "UNKNOWN_ORIGIN"
            self.entities[pid]={"state":state,"episodes":[key],"last_observation":evidence["last_detection"]}
        self.aliases[key]=pid
        self.chain_head[token]=(pid,current)
        self.trace.append({"t":end,"move":key,"presence":pid,"origin":state,"previous_chain":bool(prev),
                           "prior_stationary_s":evidence["before_motion_stationary_s"]})

    def proposal(self,row):
        move=row["episode"]
        pid=self.aliases[move]
        original=row["candidate"]
        entity=self.entities[pid]
        result="APPLIED_AS_PROPOSAL"
        if row["delta"]==1:
            if entity["state"]=="INITIAL_PRESENT":
                result="SUPPRESSED_INITIAL_PRESENCE"
            elif pid in self.accepted:
                result="SUPPRESSED_RESTART_OF_COUNTED_PRESENCE"
            else:
                self.accepted.add(pid)
                entity["state"]="PROVISIONALLY_ADDED"
        elif row["reason"]=="COUNTED_EPISODE_DIRECTIONAL_LOSS" and pid not in self.accepted:
            result="SUPPRESSED_NO_ACCEPTED_PROVISIONAL_INCREASE"
        elif self.last_delta.get(pid)==-1:
            result="SUPPRESSED_DUPLICATE_LOSS"
        self.trace.append({"t":row["t"],"move":move,"presence":pid,"delta":row["delta"],"status":result})
        if result=="APPLIED_AS_PROPOSAL":
            self.ledger.append({**row,"presence":pid,"txn":len(self.ledger)+1,"parent":None,
                                "proposal_path":original})
            self.last_delta[pid]=row["delta"]

    def reverse(self,row,end,graph,reason,pixel,observation):
        if row["txn"] in self.voided or end<=row["t"] or pixel>end or graph["available_s"]>end:
            return False
        self.voided.add(row["txn"])
        self.ledger.append({"txn":len(self.ledger)+1,"candidate":row["candidate"],"episode":row["episode"],
            "presence":row["presence"],"t":end,"delta":-row["delta"],"reason":reason,
            "seen":pixel,"parent":row["txn"],"confirmed_graph_available":graph["available_s"],
            "observation_kind":observation,
            "timing":"OBSERVED_AFTER_DECISION" if pixel>row["t"] else "LATE_CONFIRMATION_OF_EARLIER_OBSERVATION"})
        self.last_delta[row["presence"]]=-row["delta"]
        return True

    def merge(self, keep, drop):
        """Retain historic transaction targets while unifying future observations."""
        self.entities[drop]["merged_into"]=keep
        target=self.entities[keep]
        peer=self.entities[drop]
        target["episodes"].extend(peer["episodes"])
        target["last_observation"]=max(target["last_observation"],peer["last_observation"])
        for move in peer["episodes"]:
            self.aliases[move]=keep
        self.chain_head={key:(keep if pid==drop else pid,index)
                         for key,(pid,index) in self.chain_head.items()}

    def validate(self,end,graphs,current):
        if not self.correct:
            return
        for graph_id,graph in graphs:
            path=graph["path"]
            overlaps=[key for key,(e,_) in current.items()
                      if e["camera"]==graph["camera"] and shared(e["path"],path)]
            by_presence=defaultdict(list)
            for key in overlaps:
                by_presence[self.aliases[key]].append(key)
            active=[r for r in self.ledger if r["parent"] is None and r["txn"] not in self.voided
                    and r["t"]<end and r["presence"] in by_presence]
            added=[r for r in active if r["delta"]==1]
            if len(by_presence)==2 and len(added)==2 and len(active)==2:
                first,second=sorted(added,key=lambda r:r["txn"])
                left,right=[current[r["proposal_path"]][0]["path"] for r in (first,second)]
                # The park-to-move bridge must be visible to a single confirmed path.
                # Two boxes at different positions at the same time are counterevidence.
                simultaneous=set(t for t,_ in left)&set(t for t,_ in right)
                bridge=[row for t,row in path if left[-1][0]<t<right[0][0]]
                has_stationary_bridge=len(bridge)>=3 and all(normalized(bridge[0],row)<=.12 for row in bridge)
                if not simultaneous and has_stationary_bridge and graph["reason"]=="STILL":
                    if self.reverse(second,end,graph,"CONFIRMED_DUPLICATE_INCREASE",path[-1][0],"STATIONARY_BRIDGE"):
                        self.merge(first["presence"],second["presence"])
            lost=[r for r in active if r["delta"]==-1]
            if len(by_presence)==1 and len(lost)==1 and graph["reason"]=="STILL":
                old=lost[0]
                if (sum(t>old["last_pixel"] for t,_ in path)>=2 and not directional(path,-1) and
                    shared(current[old["proposal_path"]][0]["path"],path)):
                    tail=[t for t,_ in path if t>=old["last_pixel"]]
                    bridged=[t for a,t in zip(tail,tail[1:]) if t-a>.40001]
                    kind="OBSERVATION_GAP_THEN_DETECTION" if bridged else "CONTINUOUS_STATIONARY_SUPPORT"
                    self.reverse(old,end,graph,"CONFIRMED_STATIONARY_OR_RETURNED_AFTER_LOSS",path[-1][0],kind)
