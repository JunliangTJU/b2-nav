"""Binary yield option for the frozen JetBot V3 depth + laser actor."""
import torch
from torch import nn


# Use confident decisions only. A false stop on a static obstacle can deadlock navigation.
YIELD_CONFIDENCE = 0.80
HISTORY = 8  # 0.40 seconds, 20 Hz control
RELEASE_TICKS = 6  # suppress brief missing laser returns


def next_hold(decision: torch.Tensor, hold: torch.Tensor, ticks: int) -> torch.Tensor:
    return torch.where(decision, torch.full_like(hold, ticks), (hold-1).clamp_min(0))


def shift_scan(history: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    return torch.cat((history[:, 1:], obs[:, None, :36]), 1)



class YieldHead(nn.Module):
    def __init__(self, wide=False, temporal=False):
        super().__init__()
        self.temporal = temporal
        self.wide = wide or temporal
        features, hidden = (12, 48) if self.wide else (3, 24)
        if temporal:
            features += 10
        self.layers = nn.Sequential(nn.Linear(features, hidden), nn.Tanh(),
                                    nn.Linear(hidden, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, state):
        # Mirror-invariant. Min-pool across sectors so a sparse return from a
        # fork matters just as much as a wall of contiguous returns.
        rays = torch.cat((state[:, 32:36], state[:, :5]), dim=1) * 5.0
        ranges = torch.stack((rays[:, 3:6].amin(1), rays[:, 2:7].amin(1), rays.amin(1)), 1)
        x = (ranges.clamp(0., 1.2) - 0.6) * 4.
        if self.wide:
            # Fold left/right into one approach profile out to +/- 90 degrees.
            side = torch.minimum(state[:, 1:10], state[:, 27:36].flip(1)) * 5.
            x = torch.cat((x, side.clamp(0., 3.) - 1.5), dim=1)
        if self.temporal:
            # The last 36 columns are an earlier scan, never a depth or pose buffer.
            past = state[:, 43:79]
            current = torch.minimum(state[:, :10], torch.cat((state[:, :1], state[:, 27:36].flip(1)), dim=1))
            previous = torch.minimum(past[:, :10], torch.cat((past[:, :1], past[:, 27:36].flip(1)), dim=1))
            x = torch.cat((x, ((previous-current)*5.).clamp(-1., 1.)), dim=1)
        return self.layers(x).squeeze(1)


def select_action(base: torch.Tensor, brake: torch.Tensor) -> torch.Tensor:
    # This is the desired command. The V2 acceleration limits still apply.
    stop = torch.stack((-torch.ones_like(base[:, 0]), torch.zeros_like(base[:, 1])), 1)
    return torch.where(brake[:, None], stop, base)


class YieldPolicy(nn.Module):
    def __init__(self, actor, head):
        super().__init__()
        self.actor = actor
        self.head = head
        self.confidence = YIELD_CONFIDENCE
        self.history_length = HISTORY
        self.release_ticks = RELEASE_TICKS if head.temporal else 0

    @torch.jit.export
    def decide(self, obs: torch.Tensor, history: torch.Tensor, hold: torch.Tensor):
        state = torch.cat((obs[:, :43], history[:, 0]), dim=1)
        probability = self.head(state).sigmoid()
        vote = probability >= self.confidence
        action = select_action(self.actor(obs), vote | (hold > 0))
        return action, probability, shift_scan(history, obs), next_hold(vote, hold, self.release_ticks)

    @torch.jit.export
    def yield_probability(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat((obs[:, :43], obs[:, :36]), dim=1)).sigmoid()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return select_action(self.actor(obs), self.yield_probability(obs) >= self.confidence)
