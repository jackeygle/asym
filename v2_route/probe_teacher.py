"""Measure a simple privileged controller on development seeds, without rendering."""
import csv
import numpy as np
from asym_dock.env import make_env
from asym_dock.scene import BLOCK_X_MAX, BLOCK_X_MIN, BLOCK_Y_MAX, BLOCK_Y_MIN

def unit(v):
    return v / max(np.linalg.norm(v),1e-8)

class PushTeacher:
    def __init__(self):
        self.pushing=False

    def act(self,i):
        block=i["block_pos"]
        pin=i["ee_pos"]
        angle=i["target_yaw"]
        mouth=np.array([np.cos(angle),np.sin(angle)])
        sideways=np.array([-mouth[1],mouth[0]])
        offset=block-i["target_pos"]
        if i["in_dock_zone"]:
            return np.zeros(2)
        aligned=abs(offset@sideways)<.035 and i["yaw_err"]<.4
        goal=i["target_pos"] if aligned and offset@mouth>-.025 else i["target_pos"]+.15*mouth
        heading=unit(goal-block)
        if np.linalg.norm(goal-block)<.03:
            heading=-mouth
        tangent=np.array([-heading[1],heading[0]])
        yaw_delta=np.arctan2(np.sin(angle-i["block_yaw"]),np.cos(angle-i["block_yaw"]))
        contact_offset=-.045*np.clip(yaw_delta/.7,-1,1)*tangent
        relative=pin-block
        cross=relative@tangent-contact_offset@tangent
        along=relative@heading
        if self.pushing and (abs(cross)>.044 or along>.005):
            self.pushing=False
        if not self.pushing and along<-.055 and abs(cross)<.017:
            self.pushing=True
        if self.pushing:
            target=block+contact_offset+.03*heading
        else:
            target=block+contact_offset-.125*heading
            # Approach around the object if the direct route crosses it.
            if along>-.045 and np.linalg.norm(relative)<.19:
                side=1 if relative@tangent>=0 else -1
                target=block+side*.135*tangent-.065*heading
        target=np.clip(target,-.292,.292)
        return np.clip(9*(target-pin),-1,1)

def main():
    with open("runs/teacher-dev.csv","w") as out:
        writer=csv.writer(out);writer.writerow(["randomized","seed","success","distance","yaw"])
        for randomize in [False,True]:
            e=make_env(randomize);e.render=lambda:None
            for seed in range(500,524):
                _,info=e.reset(seed=seed)
                teacher=PushTeacher()
                while True:
                    _,_,term,trunc,info=e.step(teacher.act(info))
                    if term or trunc: break
                writer.writerow([randomize,seed,info["true_success"],info["centroid_err"],info["yaw_err"]])
            e.close()
if __name__=="__main__":
    main()
