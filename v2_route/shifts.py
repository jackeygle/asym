"""Public stress tests; ranges chosen locally, private distributions are unknown."""
import numpy as np
from asym_dock.env import AsymDockEnv
from asym_dock.scene import BLOCK_NOMINAL_MASS, CAM_NOMINAL_POS, look_at_quat

class StressEnv(AsymDockEnv):
    def __init__(self, split):
        self.physics = split in ("physics", "combined")
        self.visual = split in ("visual","combined")
        super().__init__(domain_rand=True,max_distractors=3 if self.physics else 2,enable_table_texture=self.visual)

    def _sample_episode_params(self, rng):
        p=super()._sample_episode_params(rng)
        if self.physics:
            p.update(mu=rng.uniform(.14,.75), com_offset=rng.uniform(-.05,.05),
                     block_mass=BLOCK_NOMINAL_MASS*rng.uniform(.65,1.5), n_distractors=int(rng.integers(1,4)))
        return p

    def _apply_visuals(self, params, rng):
        super()._apply_visuals(params,rng)
        if self.visual:
            cam=CAM_NOMINAL_POS+rng.uniform(-.035,.035,3)
            self.model.cam_pos[0]=cam
            self.model.cam_quat[0]=look_at_quat(cam,rng.uniform(-.018,.018,3))
            self.model.cam_fovy[0]=rng.uniform(47,54)
            self.model.light_diffuse[0]=rng.uniform(.4,.9,3)
            self.model.light_dir[0]=[*rng.uniform(-.5,.5,2),-1.]
            for ga,gb in self._dist_geom_ids:
                self.model.geom_rgba[[ga,gb],:3]=rng.uniform(.2,.8,3)
            if self.model.ntex:
                addr=self.model.tex_adr[0]
                h,w=self.model.tex_height[0],self.model.tex_width[0]
                nc=self.model.tex_nchannel[0]
                tile=rng.integers(4,20);y,x=np.indices((h,w))
                pix=185+18*((x//tile+y//tile)%2)
                self.model.tex_data[addr:addr+h*w*nc]=np.repeat(pix.ravel(),nc)
                if self._renderer:
                    import mujoco
                    mujoco.mjr_uploadTexture(self.model,self._renderer._mjr_context,0)
