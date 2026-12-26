"""JetBot V3 policy for a V2 state followed by row-major normalized depth.

Use torch.jit.script(model.actor) for deterministic deployment. Both that
module and model.act_inference map [N, 43 + H*W] to [N, 2] bounded actions.
"""
import torch
from torch import nn

from learning.jetbot_actor import JetbotSquashedActorCritic
from learning.jetbot_policy import OBS_SIZE

_BRANCH_SIZE = 64


class _DepthFusion(nn.Module):
    """Encode the scan and navigation state alongside a single depth image."""

    def __init__(self, height: int, width: int):
        super().__init__()
        self.height = height
        self.width = width
        self.state_size = OBS_SIZE
        self.in_features = OBS_SIZE + height * width
        self.state = nn.Sequential(nn.Linear(OBS_SIZE, _BRANCH_SIZE), nn.ELU())
        # Each padded stride-2 convolution halves the grid, rounding up.
        # Keep spatial bins so left and right obstacles remain distinct.
        grid_size = ((height + 7) // 8) * ((width + 7) // 8)
        self.depth = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
            nn.Flatten(), nn.Linear(32 * grid_size, _BRANCH_SIZE), nn.ELU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() != 2 or obs.size(1) != self.in_features:
            raise ValueError("Expected a batch of V2 states followed by flattened depth images")
        state = obs[:, :self.state_size]
        depth = obs[:, self.state_size:].reshape(obs.size(0), 1, self.height, self.width)
        return torch.cat((self.state(state), self.depth(depth)), dim=1)


class JetbotDepthActorCritic(JetbotSquashedActorCritic):
    """Independent actor and critic encoders with V2 tanh-Gaussian actions."""

    def __init__(self, num_actor_obs, num_critic_obs, num_actions,
                 depth_height=48, depth_width=64, **kwargs):
        if any(type(dim) is not int or dim <= 0 for dim in (depth_height, depth_width)):
            raise ValueError("Depth height and width must be positive integers")
        expected = OBS_SIZE + depth_height * depth_width
        if num_actor_obs != expected or num_critic_obs != expected:
            raise ValueError(f"V3 actor and critic each require {expected} observations")
        if num_actions != 2:
            raise ValueError("JetBot requires two actions for forward speed and yaw rate")

        fused_size = 2 * _BRANCH_SIZE
        super().__init__(fused_size, fused_size, num_actions, **kwargs)
        # V2 uses actor[:-1] for the Gaussian mean and actor for JIT inference.
        # Prepend the encoder so the final Tanh stays in exactly that position.
        self.actor = nn.Sequential(_DepthFusion(depth_height, depth_width), *self.actor.children())
        self.critic = nn.Sequential(_DepthFusion(depth_height, depth_width), *self.critic.children())


def register_depth_actor():
    """Expose the configured class to RSL-RL 2.1.1 in this process only."""
    import rsl_rl.runners.on_policy_runner as module
    module.JetbotDepthActorCritic = JetbotDepthActorCritic
