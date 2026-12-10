"""Presence-based experimental debits using additional outward observations."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"study-presence-memory"))
from observe import shared
from presence import Presence
from source import center
from adjudicate import directional
from packet_engine import WIDTH, HEIGHT


def clipped_outward(path, tolerance):
    previous,last=path[-2][1],path[-1][1]
    dx,dy=center(last)-center(previous)
    return ((last[0]<=tolerance and dx<0) or (last[2]>=WIDTH-tolerance and dx>0) or
            (last[1]<=tolerance and dy<0) or (last[3]>=HEIGHT-tolerance and dy>0))


class Followup(Presence):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.followup=[]

    def inspect(self,end,graph_id,graph,events,cross):
        path=graph["path"]
        if graph["available_s"]>end or path[-1][0]>end:
            raise ValueError("Unavailable graph entered current decision")
        matches=[key for key,(event,_) in events.items()
                 if event["camera"]==graph["camera"] and shared(event["path"],path)]
        ids={self.aliases[key] for key in matches}
        active=ids&self.accepted
        if not active:
            return
        eligible=[p for p in active if self.last_delta.get(p)==1]
        pid=eligible[0] if len(eligible)==1 else None
        issue="ALREADY_DEBITED_OR_AMBIGUOUS_PRESENCE"
        anchor=None
        if pid and len(ids)==1:
            anchor=max(events[k][0]["path"][-1][0] for k in matches)
            newer=[(t,row) for t,row in path if t>anchor]
            if graph["reason"]!="LOST":
                issue="GRAPH_STILL_OBSERVED_OR_SEGMENT_CONTINUES"
            elif any(key in cross for key in matches):
                issue="CROSS_CAMERA_CONTINUATION_UNRESOLVED"
            elif any(event["last_detection"]>path[-1][0] for key,(event,_) in events.items()
                     if self.aliases[key]==pid):
                issue="LATER_DETECTOR_OBSERVATION"
            elif not directional(path,-1):
                issue="NO_CONFIRMED_OUTWARD_PATH"
            elif len(newer)<2:
                issue="INSUFFICIENT_ADDITIONAL_OBSERVATIONS"
            elif not directional(path[-6:],-1) or not clipped_outward(path,self.cfg["frame_edge_margin_px"]):
                issue="NO_OBSERVED_OUTWARD_FRAME_EDGE"
            else:
                issue="PROVISIONAL_DEBIT_EXTENDED_OUTWARD_EDGE"
                first=next(r for r in self.ledger if r["presence"]==pid and r["delta"]==1)
                self.ledger.append({"txn":len(self.ledger)+1,"candidate":graph_id,"episode":first["episode"],
                    "presence":pid,"t":end,"delta":-1,"reason":issue,"parent":None,
                    "seen":path[-1][0],"path_available":graph["available_s"],"last_pixel":path[-1][0],
                    "proposal_path":matches[0]})
                self.last_delta[pid]=-1
        self.followup.append({"t":end,"graph":graph_id,"presence":pid,"reason":issue,
                              "image_anchor":anchor,"last_graph_observation":path[-1][0]})
