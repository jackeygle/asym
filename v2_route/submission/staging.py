"""Planar feedback control using target-frame waypoints and offset pushes."""
import numpy as np
from submission.controller import unit

class StagingController:
    def __init__(self, variant=0):
        self.pushing=False
        self.variant=variant
        self.last_pos=None
        self.stall=0
        self.escape=0
        self.attempt=0

    def act(self,i):
        pos=i['block_pos'];dock=i['target_pos'];pin=i['ee_pos']
        if i['in_dock_zone']: return np.zeros(2)
        yaw=i['target_yaw'];u=np.array([np.cos(yaw),np.sin(yaw)]);v=np.array([-u[1],u[0]])
        f=(pos-dock)@u;s=(pos-dock)@v
        yaw_error=np.arctan2(np.sin(yaw-i['block_yaw']),np.cos(yaw-i['block_yaw']))
        k=self.variant
        stage=(.13,.17,.20)[k%3]
        if f<.045 and abs(s)>.088:
            goal=dock+stage*u+np.sign(s)*max(.15,abs(s))*v
        elif f<-.055:
            goal=dock-.10*u+(1 if s>=0 else -1)*.19*v
        elif abs(s)<(.034 if k%2 else .052) and abs(yaw_error)<(.45 if k%2 else .65):
            goal=dock
        else:
            goal=dock+stage*u
        direction=unit(goal-pos)
        if np.linalg.norm(goal-pos)<.024: direction=-u
        normal=np.array([-direction[1],direction[0]])
        relative=pin-pos
        lever=(.035,.053,.074)[(k//3)%3]
        contact=-lever*np.tanh(yaw_error*(2.5 if k%2 else 4.))
        along=relative@direction
        cross=relative@normal-contact
        if self.last_pos is not None and np.linalg.norm(pos-self.last_pos)<.00065: self.stall+=1
        else: self.stall=0
        self.last_pos=pos.copy()
        if self.stall>32 and self.escape==0:
            self.escape=12;self.attempt+=1;self.stall=0;self.pushing=False
        if self.escape:
            self.escape-=1
            aim=pos-.11*direction+normal*(.10 if self.attempt%2 else -.10)
        else:
            if self.pushing and (abs(cross)>.053 or along>.022): self.pushing=False
            if along<-.035 and abs(cross)<.027: self.pushing=True
            if self.pushing: aim=pos+.065*direction+contact*normal
            else:
                aim=pos-.118*direction+contact*normal
                if along>-.040 and np.linalg.norm(relative)<.20:
                    sign=1 if relative@normal>=contact else -1
                    aim=pos-.074*direction+sign*.136*normal
        delta=np.clip(aim,-.293,.293)-pin
        return np.clip((12 if k%2 else 9)*delta,-1,1)
