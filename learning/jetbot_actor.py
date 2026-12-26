"""Bounded Gaussian policy with the tanh log-Jacobian included in PPO likelihoods.

RSL-RL's analytical KL uses the latent Gaussian parameters. KL is invariant
under the shared invertible tanh transform; these are deliberately NOT the
post-transform action mean/std. JIT export includes the deterministic tanh.
"""
import math
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


class JetbotSquashedActorCritic(nn.Module):
    is_recurrent = False

    def __init__(self, num_actor_obs, num_critic_obs, num_actions,
                 actor_hidden_dims=(128,128), critic_hidden_dims=(128,128),
                 activation='elu', init_noise_std=.35, min_noise_std=.08, max_noise_std=.5):
        super().__init__()
        if activation != 'elu' or not 0 < min_noise_std <= init_noise_std <= max_noise_std:
            raise ValueError('Invalid bounded actor configuration')
        def mlp(n_in, hidden, n_out):
            layers=[]
            for width in hidden:
                layers.extend([nn.Linear(n_in,width), nn.ELU()]);n_in=width
            layers.append(nn.Linear(n_in,n_out))
            return nn.Sequential(*layers)
        self.actor = mlp(num_actor_obs,actor_hidden_dims,num_actions)
        nn.init.orthogonal_(self.actor[-1].weight,gain=.01)
        nn.init.zeros_(self.actor[-1].bias)
        self.actor.add_module('squash',nn.Tanh())
        self.critic = mlp(num_critic_obs,critic_hidden_dims,1)
        self.log_std = nn.Parameter(torch.full((num_actions,),math.log(init_noise_std)))
        self.min_log_std,self.max_log_std = math.log(min_noise_std),math.log(max_noise_std)
        self.distribution = None

    @property
    def std(self):
        return self.log_std.clamp(self.min_log_std,self.max_log_std).exp()

    def reset(self,dones=None):
        pass

    def update_distribution(self,observations):
        mean = self.actor[:-1](observations)
        self.distribution = Normal(mean, self.std.expand_as(mean),validate_args=False)

    def act(self,observations,**kwargs):
        self.update_distribution(observations)
        return self.distribution.sample().tanh()

    def get_actions_log_prob(self,actions):
        clipped = actions.clamp(-1+1e-6,1-1e-6)
        latent = torch.atanh(clipped)
        log_jacobian = 2*(math.log(2)-latent-F.softplus(-2*latent))
        return (self.distribution.log_prob(latent)-log_jacobian).sum(-1)

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        # Reparameterized MC estimate of transformed entropy, including its
        # mean gradient: excessive saturation is not rewarded as exploration.
        latent = self.distribution.rsample()
        jacobian = 2*(math.log(2)-latent-F.softplus(-2*latent))
        return (self.distribution.entropy()+jacobian).sum(-1)

    def act_inference(self,observations):
        return self.actor(observations)

    def evaluate(self,critic_observations,**kwargs):
        return self.critic(critic_observations)


def register_actor():
    # RSL-RL 2.1.1 resolves configured classes in this module. Register only in
    # the current interpreter; do not patch the installed third-party files.
    import rsl_rl.runners.on_policy_runner as module
    module.JetbotSquashedActorCritic = JetbotSquashedActorCritic
