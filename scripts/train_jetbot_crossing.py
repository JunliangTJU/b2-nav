"""Fit a binary option over V3 using privileged demonstrations then clipped PPO."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from torch.nn import functional as F
import torchvision  # Bind the CUDA build before importing Kit.
import yaml
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--base', type=Path, default=ROOT/'outputs/training/jetbot_ppo/v3_2700_deploy')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--rehearsal', type=Path, help='Laser traces from successful static V3 navigation')
parser.add_argument('--temporal', action='store_true', help='Use wide profile, prior scan and delayed release')
parser.add_argument('--wide', action='store_true', help='Include the side profile for earlier detection')
parser.add_argument('--eval-deploy', type=Path, help='Evaluate an exported temporal policy and its frozen base without training')
parser.add_argument('--seed', type=int, default=2717)
parser.add_argument('--num-envs', type=int, default=64)
parser.add_argument('--iterations', type=int, default=24)
parser.add_argument('--horizon', type=int, default=48)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.wide = args.wide or args.temporal
if not args.headless or min(args.horizon, args.iterations, args.num_envs) <= 0:
    parser.error('Requires --headless, positive horizon, iterations and num-envs')
args.enable_cameras = True
assets = ROOT/'.runtime/assets/Assets/Isaac/4.5'
args.kit_args = ' '.join([args.kit_args or ''] + [
    f'--/persistent/isaac/asset_root/{key}={assets}' for key in ('cloud', 'default', 'nvidia')])
launcher = AppLauncher(args)
from learning.jetbot_env import JetbotEnvCfg
from learning.jetbot_v3_env import configure_depth
from learning.jetbot_crossing_env import JetbotCrossingEnv
from learning.jetbot_yield import (YieldHead, select_action, YIELD_CONFIDENCE, HISTORY, RELEASE_TICKS, next_hold, shift_scan)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def summary(rows):
    return dict(episodes=len(rows), successes=sum(int(r[1]) for r in rows),
                collisions=sum(int(r[2]) for r in rows), timeouts=sum(int(r[3]) for r in rows))


class Trainer:
    def __init__(self, env, actor):
        self.env, self.actor = env, actor
        self.head = YieldHead(args.wide, args.temporal).to(env.device)
        self.lookahead = 2.25 if args.temporal else (1.65 if args.wide else .8)
        self.critic = nn.Sequential(nn.Linear(79, 64), nn.Tanh(), nn.Linear(64, 32),
                                    nn.Tanh(), nn.Linear(32, 1)).to(env.device)
        self.params = list(self.head.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam([{'params': self.head.parameters(), 'lr': 0.0005},
                                     {'params': self.critic.parameters(), 'lr': 0.003}])
        self.obs = env.reset()[0]['policy']
        self.clear_history()

    def clear_history(self):
        self.history = self.obs[:, None, :36].repeat(1, HISTORY, 1)
        self.hold = torch.zeros_like(self.obs[:, 0], dtype=torch.long)

    def state(self):
        return torch.cat((self.obs[:, :43], self.history[:, 0]), 1)

    @torch.no_grad()
    def advance(self, brake):
        action = select_action(self.actor(self.obs), brake | (self.hold > 0))
        self.history = shift_scan(self.history, self.obs)
        self.hold = next_hold(brake, self.hold, RELEASE_TICKS if args.temporal else 0)
        out, reward, terminated, truncated, info = self.env.step(action)
        self.obs = out['policy']
        done = terminated | truncated
        self.history = torch.where(done[:, None, None], self.obs[:, None, :36], self.history)
        self.hold.masked_fill_(done, 0)
        return reward, done

    def rehearsal(self):
        # Preserve drive decisions on feasible, cluttered paths. Add a variety
        # of synthetic close returns to cover sparse and angled fork edges.
        rows = [json.loads(line)['ranges'] for line in args.rehearsal.read_text().splitlines()]
        static = torch.ones((len(rows), 79), device=self.env.device)
        static[:, :36] = static.new_tensor(rows) / 5.
        past = (torch.arange(len(static), device=static.device) - HISTORY).clamp_min(0)
        static[:, 43:] = static[past, :36]
        if not torch.isfinite(static).all():
            raise ValueError('Invalid range in static trace')
        n = 4096
        near = static[torch.randint(len(static), (n,), device=static.device)]
        radius = 4 if args.temporal else 2
        col = torch.randint(-radius, radius+1, (n,), device=static.device) % 36
        near[torch.arange(n, device=static.device), col] = (.10 + .44*torch.rand(n, device=static.device))/5.
        drive = static.repeat(12, 1)
        if args.wide:
            # Vary sensor readings and angular alignment on saved free paths.
            drive[:, :36] += .006 * torch.randn_like(drive[:, :36])
        x = torch.cat((drive, near))
        y = torch.zeros(len(x), device=x.device)
        y[-n:] = 1
        return x, y

    def warm_start(self):
        states, labels = [], []
        for i in range(520 if args.temporal else 280):
            y = self.env.teacher_brake(self.lookahead)
            states.append(self.state())
            labels.append(y.float())
            self.advance(y)
        x, y = torch.cat(states), torch.cat(labels)
        print('DEMO', len(y), 'brake fraction', y.mean().item(), summary(self.env.completed), flush=True)
        if not .005 < y.mean().item() < .85:
            raise RuntimeError('Degenerate teacher rollouts')
        if args.rehearsal:
            self.replay = self.rehearsal()
            x, y = torch.cat((x, self.replay[0])), torch.cat((y, self.replay[1]))
        # Oversample rare close-range decisions including the leading edge.
        weights = 1. + (4. if args.temporal else 1.) * y
        opt = torch.optim.Adam(self.head.parameters(), lr=.008)
        for _ in range(750 if args.temporal else 420):
            ix = torch.randint(len(x), (512,), device=x.device)
            loss = F.binary_cross_entropy_with_logits(self.head(x[ix]), y[ix], weight=weights[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
        print('WARM_START', loss.item(), 'accuracy', ((self.head(x)>0)==y.bool()).float().mean().item(), flush=True)
        self.env.completed.clear()

    @torch.no_grad()
    def rollout(self):
        rows = []
        for _ in range(args.horizon):
            x = self.state()
            value = self.critic(x).squeeze(1)
            dist = torch.distributions.Bernoulli(logits=self.head(x))
            choice = dist.sample()
            teacher = self.env.teacher_brake(self.lookahead).float()
            reward, done = self.advance(choice.bool())
            rows.append((x, choice, dist.log_prob(choice), value, reward.clone(), ~done, teacher))
        x, a, old, v, r, live, y = [torch.stack(part) for part in zip(*rows)]
        after = self.critic(self.state()).squeeze(1)
        adv = torch.zeros_like(v)
        gae = torch.zeros_like(after)
        for t in reversed(range(len(v))):
            delta = r[t] + .995*live[t]*after - v[t]
            gae = delta + .995*.95*live[t]*gae
            adv[t] = gae
            after = v[t]
        targets = v+adv
        adv = (adv-adv.mean())/(adv.std()+1e-6)
        return [t.flatten(0, 1) for t in (x, a, old, adv, targets, y)]

    def update(self):
        x, a, old, adv, targets, y = self.rollout()
        for _ in range(4):
            for ix in torch.randperm(len(x), device=x.device).chunk(4):
                logits = self.head(x[ix])
                dist = torch.distributions.Bernoulli(logits=logits)
                ratio = torch.exp(dist.log_prob(a[ix]) - old[ix])
                surrogate = torch.minimum(ratio*adv[ix], ratio.clamp(.8, 1.2)*adv[ix]).mean()
                imitation = F.binary_cross_entropy_with_logits(logits, y[ix], weight=1.+2.*y[ix])
                if args.rehearsal:
                    static, target = self.replay
                    j = torch.randint(len(static), (256,), device=x.device)
                    imitation = imitation + 3.*F.binary_cross_entropy_with_logits(self.head(static[j]), target[j])
                critic = F.mse_loss(self.critic(x[ix]).squeeze(1), targets[ix])
                loss = -surrogate + .5*critic + .10*imitation - .003*dist.entropy().mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=True)
                self.opt.step()
        return dict(yield_fraction=a.mean().item(), surrogate=surrogate.item(),
                    critic=critic.item(), imitation=imitation.item(), **summary(self.env.completed))

    @torch.no_grad()
    def evaluate(self, use_head, seed, deployed=None):
        self.obs = self.env.reset(seed=seed)[0]['policy']
        self.clear_history()
        self.env.completed.clear()
        cases = torch.stack([self.env.last_xy[:, 0], self.env.last_xy[:, 1], self.env.truck_velocity,
                              self.env.truck_active.float(), self.env.truck_cross, self.env.fork_trim,
                              self.env.truck_xy[:, 1]], dim=-1).cpu().tolist()
        first = {}
        for _ in range(self.env.max_episode_length+2):
            if use_head and deployed is not None:
                action, _, self.history, self.hold = deployed.decide(self.obs, self.history, self.hold)
                out, _, terminated, truncated, _ = self.env.step(action)
                self.obs = out['policy']
                done = terminated | truncated
                self.history = torch.where(done[:, None, None], self.obs[:, None, :36], self.history)
                self.hold.masked_fill_(done, 0)
            else:
                brake = self.head(self.state()).sigmoid() >= YIELD_CONFIDENCE if use_head else torch.zeros_like(self.obs[:, 0], dtype=torch.bool)
                self.advance(brake)
            while self.env.completed:
                row = self.env.completed.popleft()
                first.setdefault(int(row[0]), row)
            if len(first) == self.env.num_envs:
                break
        if len(first) != self.env.num_envs:
            raise RuntimeError('Missing evaluation episodes')
        return dict(**summary(first.values()), rows=first, cases=cases)


def main():
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    base = args.base.resolve()
    path = base/'exported/policy.pt'
    meta = json.loads((base/'metadata.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta['policy_sha256']:
        raise RuntimeError('Base policy integrity mismatch')
    config = yaml.safe_load((base/'run_config.yaml').read_text())
    cfg = JetbotEnvCfg()
    for key, value in config['environment'].items():
        if key != 'num_envs':
            setattr(cfg, key, value)
    cfg.seed, cfg.sim.device = args.seed, args.device
    cfg.scene.num_envs, cfg.scene.env_spacing = args.num_envs, 10.
    cfg.arena_half, cfg.episode_length_s, cfg.difficulty, cfg.path_targets = 4.5, 15., 'easy', False
    configure_depth(cfg, config)
    if args.eval_deploy:
        candidate = args.eval_deploy.resolve()
        manifest = json.loads((candidate/'metadata.json').read_text())
        jit = candidate/'exported/policy.pt'
        if (hashlib.sha256(jit.read_bytes()).hexdigest() != manifest['policy_sha256']
                or manifest['adaptation']['base_policy_sha256'] != meta['policy_sha256']):
            raise ValueError('Inconsistent deployment weights')
        deployed = torch.jit.load(str(jit), map_location=cfg.sim.device).eval()
        save_json(output/'settings.json', dict(base=str(base), base_sha256=meta['policy_sha256'],
                  policy=str(candidate), policy_sha256=manifest['policy_sha256'],
                  eval_seed=args.seed, num_envs=args.num_envs))
    else:
        save_json(output/'settings.json', dict(base=str(base), base_sha256=meta['policy_sha256'],
              seed=args.seed, num_envs=args.num_envs, iterations=args.iterations, horizon=args.horizon,
              wide=args.wide, temporal=args.temporal, yield_confidence=YIELD_CONFIDENCE, rehearsal=str(args.rehearsal) if args.rehearsal else None,
              objective='binary clipped PPO + teacher BCE', demo_steps=520 if args.temporal else 280, eval_seed=args.seed+10000))
    actor = torch.jit.load(str(path), map_location=cfg.sim.device).eval()
    env = JetbotCrossingEnv(cfg, config['depth'])
    try:
        t = Trainer(env, actor)
        if args.eval_deploy:
            reference = None
            for name in ('base', 'adapted'):
                result = t.evaluate(name=='adapted', args.seed, deployed)
                if reference is None:
                    reference = result['cases']
                elif reference != result['cases']:
                    raise RuntimeError('Mismatched test cases')
                save_json(output/(name+'_eval.json'), result)
                print('EVALUATION', name, {k:v for k,v in result.items() if k not in ('rows','cases')}, flush=True)
            return
        start = time.monotonic()
        t.warm_start()
        torch.save(t.head.state_dict(), output/'warm_start.pt')
        for i in range(1, args.iterations+1):
            stats = dict(iteration=i, **t.update(), elapsed_s=time.monotonic()-start)
            with (output/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(stats, allow_nan=False)+'\n')
            if i == 1 or i % 4 == 0 or i == args.iterations:
                print('PPO', stats, flush=True)
                torch.save(t.head.state_dict(), output/f'yield_{i}.pt')
        save_json(output/'trained.json', dict(elapsed_s=time.monotonic()-start,
                  peak_torch_gb=torch.cuda.max_memory_allocated()/1e9))
        for name in ['base', 'adapted']:
            result = t.evaluate(name=='adapted', args.seed+10000)
            save_json(output/(name+'_eval.json'), result)
            print('EVALUATION', name, {k:v for k,v in result.items() if k not in ('rows','cases')}, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    try:
        main()
    finally:
        launcher.app.close()
