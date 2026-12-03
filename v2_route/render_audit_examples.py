"""Render two oracle failures and one current RGB replay without changing old GIFs."""
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from audit_failures import OUT, ROOT, contacts
from evaluate import Monitor
from shifts import StressEnv
from submission.keypoints import LandmarkPolicy


def main():
    out = OUT / 'current_replays'
    out.mkdir(exist_ok=True)
    policy = LandmarkPolicy(str(ROOT / 'runs/v2/landmarks-24.pt'), 12)
    for seed, oracle in [(920417, True), (921202, True), (921202, False)]:
        env = StressEnv('id')
        obs, info = env.reset(seed=seed)
        control = Monitor(False)
        policy.reset()
        policy.control = control
        frames = []
        while True:
            done = info['true_success'] or info['step'] >= env.max_steps
            if info['step'] % 2 == 0 or done:
                canvas = Image.new('RGB', (384, 480), '#152238')
                canvas.paste(Image.fromarray(obs['rgb']).resize((384, 384), Image.Resampling.NEAREST))
                wall, touch, pinwall = contacts(env)
                text = [f'CURRENT {"ORACLE" if oracle else "RGB"} | Seed {seed} | Step {info["step"]}',
                        f'Block-wall {wall} | Pin-block {touch} | Pin-wall {pinwall}',
                        f'Distance {100*info["centroid_err"]:.1f} cm | Yaw {np.degrees(info["yaw_err"]):.1f} deg',
                        f'Switches {control.switches} | ' + ('SUCCESS' if info['true_success'] else 'TIMEOUT' if done else 'RUNNING')]
                draw = ImageDraw.Draw(canvas)
                for k, line in enumerate(text):
                    draw.text((8, 389+22*k), line, fill='white', font=ImageFont.load_default(size=13))
                frames.append(canvas)
            if done:
                break
            action = control.act(info) if oracle else policy.act(obs['rgb'], obs['proprio'])
            obs, _, _, _, info = env.step(action)
        path = out / f'id-{seed}-{"oracle_A" if oracle else "rgb_A"}.gif'
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0, disposal=2)
        print(path, 'success', info['true_success'], flush=True)
        env.close()


if __name__ == '__main__':
    main()
