"""Do not release an approaching collision or prefer contradictory F evidence."""
from collections import Counter

from audit import TracedAnonymous, old


class Corrected(TracedAnonymous):
    def __init__(self,fps):
        super().__init__("I_stationary",fps,old.prior.CFG,old.prior.PIXEL_SETTINGS,old.prior.SETTINGS,old.SETTINGS)
        self.corrections=Counter()
        self.blocked=set()

    @staticmethod
    def approaching(hold,t):
        delta=hold.other.velocity-hold.own.velocity
        relative=hold.other.at(t)-hold.own.at(t)
        return bool(relative@delta<0)

    def assignment(self,t,dets,image,active,hints):
        self.blocked.clear()
        return super().assignment(t,dets,image,active,hints)

    def exit_options(self,key,t,dets,image,occupied):
        hold=self.holds[key]
        if self.approaching(hold,t):
            self.blocked.add(key)
            self.corrections["keep_group_while_approaching"]+=1
            return []
        found=super().exit_options(key,t,dets,image,occupied)
        if not found:
            return found
        candidates=super().suspended_options(key,hold,t,dets,occupied,
                                             self.frozen_signatures.get(key,((),())))
        frozen=found[0][1]
        anonymous=candidates[0][0] if candidates else None
        if anonymous is not None and anonymous!=frozen:
            self.blocked.add(key)
            self.corrections["hold_on_confirmed_path_conflict"]+=1
            return []
        normal=self.stage.get(key,{}).get("normal_candidate")
        if normal is not None and tuple(dets[frozen,:4])!=normal:
            self.corrections["conflict_with_stale_box_examined"]+=1
        return found

    def suspended_options(self,key,hold,t,dets,occupied,signatures):
        if key in self.blocked or self.approaching(hold,t):
            return []
        return super().suspended_options(key,hold,t,dets,occupied,signatures)
