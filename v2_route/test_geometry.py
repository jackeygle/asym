"""Collision and coordinate regression tests for the deployment planner."""
import unittest
import numpy as np
from submission.geometry import Rectangle, rotation, path, clear
from submission.planned import POLYGON, dock_obstacles, block_obstacles


class CollisionTests(unittest.TestCase):
    def test_swept_segment_catches_wall_between_clear_endpoints(self):
        box = Rectangle([0,0],[.01,.10])
        self.assertFalse(box.contains([-.2,0]))
        self.assertFalse(box.contains([.2,0]))
        self.assertTrue(box.intersects([-.2,0],[.2,0]))
        self.assertFalse(box.intersects([-.2,.11],[.2,.11]))

    def test_rotated_collision_has_same_answer(self):
        r = rotation(.71)
        box = Rectangle([.03,-.04],[.01,.10],.71)
        a = np.array([-.2,0])@r.T+box.center
        b = np.array([.2,0])@r.T+box.center
        self.assertTrue(box.intersects(a,b))

    def test_visibility_path_avoids_entire_segment(self):
        boxes = [Rectangle([0,0],[.03,.12])]
        route = path(np.array([-.2,0]),np.array([.2,0]),boxes)
        self.assertIsNotNone(route)
        self.assertGreater(len(route),2)
        for a,b in zip(route,route[1:]):
            self.assertTrue(clear(a,b,boxes))
            for t in np.linspace(0,1,101):
                self.assertFalse(any(o.contains(a+t*(b-a)) for o in boxes))

    def test_wall_spanning_workspace_is_unreachable(self):
        route = path(np.array([-.2,0]),np.array([.2,0]),[Rectangle([0,0],[.03,.31])])
        self.assertIsNone(route)

    def test_geometry_matches_mujoco_scene(self):
        # Compare actual benchmark footprints, rather than a second hand-coded
        # copy of the planner dimensions. This catches centroid/frame mistakes.
        from asym_dock.env import AsymDockEnv
        env = AsymDockEnv()
        env.render = lambda: None
        try:
            _, info = env.reset(seed=51)
            for ids, boxes in [(env._dock_wall_geom_ids,dock_obstacles(info,0.)),
                               (env._block_geom_ids,block_obstacles(info,0.))]:
                for geom_id, box in zip(ids,boxes):
                    np.testing.assert_allclose(env.data.geom_xpos[geom_id,:2],box.center,atol=1e-5)
                    np.testing.assert_allclose(env.model.geom_size[geom_id,:2],box.half,atol=1e-5)
        finally:
            env.close()

    def test_existing_front_controller_matches_B(self):
        from evaluate import Monitor
        from shifts import StressEnv
        from submission.planned import PlannedController
        env = StressEnv('id')
        env.render = lambda: None
        try:
            _, info = env.reset(seed=930200)
            old, new = Monitor(True), PlannedController()
            for _ in range(200):
                state = dict(info,in_dock_zone=info['centroid_err']<.020 and info['yaw_err']<.17)
                a,b = old.act(state),new.act(state)
                np.testing.assert_array_equal(a,b)
                _,_,done,_,info = env.step(a)
                if done:
                    break
            self.assertEqual(new.phase,'existing_front')
        finally:
            env.close()

    def test_route_stage_survives_object_rotation(self):
        from submission.planned import PlannedController
        c = PlannedController()
        info = dict(block_pos=np.array([-.15,-.23]),block_yaw=0.,
                    target_pos=np.zeros(2),target_yaw=0.)
        c.waypoint(info)
        self.assertEqual(c.phase,'advance')
        side = c.side
        info['block_yaw'] = .6
        info['block_pos'] = np.array([-.05,-.21])
        c.waypoint(info)
        self.assertEqual(c.phase,'advance')
        self.assertEqual(c.side,side)


if __name__ == '__main__':
    unittest.main()
