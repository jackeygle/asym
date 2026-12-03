"""Switch contact strategy only after persistent lack of pose progress."""
import numpy as np
from submission.controller import PushTeacher
from submission.staging import StagingController

class RecoveryController:
    def __init__(self, variant):
        self.staged=variant==11
        self.limit=30 if variant==12 else 45
        self.restart()

    def restart(self):
        self.control=StagingController(3) if self.staged else PushTeacher()
        self.best=np.inf
        self.stalled=0

    def act(self, info):
        distance=np.linalg.norm(info['block_pos']-info['target_pos'])
        cost=distance+.055*info['yaw_err']
        if cost<self.best-.009:
            self.best=cost
            self.stalled=0
        else:
            self.stalled+=1
        if self.stalled>=self.limit:
            self.staged=not self.staged
            self.restart()
        return self.control.act(info)


class WaypointRecoveryController:
    """Deployment version of evaluate.Monitor(True), including waypoint progress."""
    def __init__(self):
        self.base = RecoveryController(12)
        self.last = None
        self.adjustment = 0.

    @staticmethod
    def waypoint(info, staged):
        if not staged or info['in_dock_zone']:
            return None
        yaw = info['target_yaw']
        u = np.array([np.cos(yaw),np.sin(yaw)])
        v = np.array([-u[1],u[0]])
        f,s = (info['block_pos']-info['target_pos']) @ np.column_stack((u,v))
        if f < .045 and abs(s) > .088:
            return info['target_pos']+.13*u+np.sign(s)*max(.15,abs(s))*v
        if f < -.055:
            return info['target_pos']-.10*u+(1 if s>=0 else -1)*.19*v
        return None

    def act(self, info):
        pos = info['block_pos']
        cost = np.linalg.norm(pos-info['target_pos'])+.055*info['yaw_err']
        base = self.base
        previous_mode = base.staged
        if self.last is not None:
            old_pos,old_cost,goal = self.last
            if goal is not None:
                gain = np.linalg.norm(old_pos-goal)-np.linalg.norm(pos-goal)
                self.adjustment += -gain-(cost-old_cost)
        score = cost+self.adjustment
        if score < base.best-.009:
            base.best,base.stalled = score,0
        else:
            base.stalled += 1
        if base.stalled >= base.limit:
            base.staged = not base.staged
            base.restart()
        action = base.control.act(info)
        if previous_mode != base.staged:
            self.adjustment = 0.
        self.last = pos.copy(),cost,self.waypoint(info,base.staged)
        return action
