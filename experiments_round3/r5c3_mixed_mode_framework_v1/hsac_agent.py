"""Adapted Hierarchical Soft Actor-Critic (H-SAC) for Joint Channel, Mode, and UL Power Control.

Faithful algorithmic adaptation of:
  N. Abdolkhani and W. Hamouda, "Hybrid Cognitive IoT With Cooperative Caching and SWIPT-EH:
  A Hierarchical Reinforcement Learning Framework," IEEE Internet of Things Journal,
  vol. 13, no. 3, pp. 4277-4291, Feb. 2026.

Adaptation for Cognitive Vehicular Networks (Panel C / R5-C3):
  - Retains the core hierarchical SAC structure for mixed discrete-continuous hybrid access:
      * High-level Discrete SAC selects joint (channel, access mode in {OL, UL} or Defer)
        under the exact matched feasibility mask (21 discrete actions for M=10).
      * Low-level Continuous SAC selects the continuous underlay transmit-power scaling
        factor alpha in [0.05, 1.0] whenever the high-level policy selects an UL action,
        which is executed as P_tx = alpha * min(P_cap, ceiling * P_max).
  - Omits SWIPT energy-harvesting time-switching and cooperative caching states that are
    absent in the CVN access environment.
  - Consumes the exact matched 77-dim Eqs. (29)-(30) observation interface with server-side
    predictive guidance neutralized, ensuring 100% matched sensing, interference limits,
    and access opportunities with the DDQN controllers.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _DiscreteActor(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(obs)
        masked_logits = logits.masked_fill(~mask, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        probs = log_probs.exp()
        # Zero out numerical residue on illegal actions and renormalize
        probs = probs * mask.float()
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        log_probs = torch.where(mask, torch.log(probs.clamp_min(1e-8)), torch.zeros_like(probs))
        return probs, log_probs


class _DiscreteCritic(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 128) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(obs), self.q2(obs)


class _ContinuousPowerActor(nn.Module):
    """Low-level continuous SAC actor outputting UL power scale alpha in [min_scale, 1.0]."""

    def __init__(self, in_dim: int, hidden: int = 128, min_scale: float = 0.05) -> None:
        super().__init__()
        self.min_scale = float(min_scale)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, 1)
        self.log_std = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        mu = self.mu(h)
        log_std = self.log_std(h).clamp(-4.0, 1.0)
        std = log_std.exp()
        if deterministic:
            u = mu
            log_prob = torch.zeros_like(u)
        else:
            eps = torch.randn_like(mu)
            u = mu + std * eps
            # Gaussian log-prob with sigmoid Jacobian correction
            log_prob_u = -0.5 * (((u - mu) / std.clamp_min(1e-6)) ** 2 + 2.0 * log_std + math.log(2.0 * math.pi))
            s = torch.sigmoid(u)
            log_det = torch.log((s * (1.0 - s)).clamp_min(1e-6))
            log_prob = log_prob_u - log_det
        s = torch.sigmoid(u)
        alpha = self.min_scale + (1.0 - self.min_scale) * s
        return alpha.squeeze(-1), log_prob.squeeze(-1)


class _ContinuousPowerCritic(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(in_dim + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim + 1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([x, alpha.unsqueeze(-1)], dim=-1)
        return self.q1(inp).squeeze(-1), self.q2(inp).squeeze(-1)


class AdaptedHSACAgent:
    """Shared-parameter two-level H-SAC agent for N vehicles over M channels."""

    def __init__(
        self,
        obs_dim: int,
        num_channels: int = 10,
        num_actions: int = 21,
        seed: int = 1,
        hidden: int = 128,
        gamma: float = 0.97,
        tau: float = 0.005,
        lr_high: float = 3e-4,
        lr_low: float = 3e-4,
        batch_size: int = 64,
        buffer_size: int = 100000,
        warmup: int = 512,
        update_every: int = 4,
        device: str | None = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.num_channels = int(num_channels)
        self.num_actions = int(num_actions)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.batch_size = int(batch_size)
        self.buffer_size = int(buffer_size)
        self.warmup = int(warmup)
        self.update_every = int(update_every)
        self.rng = np.random.default_rng(int(seed))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        torch.manual_seed(int(seed))
        # High-level discrete SAC
        self.high_actor = _DiscreteActor(obs_dim, num_actions, hidden).to(self.device)
        self.high_critic = _DiscreteCritic(obs_dim, num_actions, hidden).to(self.device)
        self.high_critic_target = _DiscreteCritic(obs_dim, num_actions, hidden).to(self.device)
        self.high_critic_target.load_state_dict(self.high_critic.state_dict())

        self.high_actor_opt = torch.optim.Adam(self.high_actor.parameters(), lr=lr_high)
        self.high_critic_opt = torch.optim.Adam(self.high_critic.parameters(), lr=lr_high)
        self.target_entropy_high = 0.45 * math.log(float(num_actions))
        self.log_alpha_high = torch.tensor(math.log(0.15), dtype=torch.float32, device=self.device, requires_grad=True)
        self.alpha_high_opt = torch.optim.Adam([self.log_alpha_high], lr=lr_high)

        # Low-level continuous SAC for UL power control (conditioned on obs + selected channel one-hot)
        low_in = obs_dim + num_channels
        self.low_actor = _ContinuousPowerActor(low_in, hidden, min_scale=0.05).to(self.device)
        self.low_critic = _ContinuousPowerCritic(low_in, hidden).to(self.device)
        self.low_critic_target = _ContinuousPowerCritic(low_in, hidden).to(self.device)
        self.low_critic_target.load_state_dict(self.low_critic.state_dict())

        self.low_actor_opt = torch.optim.Adam(self.low_actor.parameters(), lr=lr_low)
        self.low_critic_opt = torch.optim.Adam(self.low_critic.parameters(), lr=lr_low)
        self.target_entropy_low = -0.5
        self.log_alpha_low = torch.tensor(math.log(0.1), dtype=torch.float32, device=self.device, requires_grad=True)
        self.alpha_low_opt = torch.optim.Adam([self.log_alpha_low], lr=lr_low)

        # Pre-allocated circular replay buffer (compact float32)
        self._obs = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self._next_obs = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self._mask = np.zeros((buffer_size, num_actions), dtype=bool)
        self._next_mask = np.zeros((buffer_size, num_actions), dtype=bool)
        self._act = np.zeros((buffer_size,), dtype=np.int64)
        self._ul_scale = np.ones((buffer_size,), dtype=np.float32)
        self._rew = np.zeros((buffer_size,), dtype=np.float32)
        self._done = np.zeros((buffer_size,), dtype=np.float32)
        self._ptr = 0
        self._size = 0
        self._steps = 0

        # Diagnostics for Gate 2 health check
        self.last_high_critic_loss = float("nan")
        self.last_high_actor_loss = float("nan")
        self.last_low_critic_loss = float("nan")
        self.last_low_actor_loss = float("nan")
        self.high_updates = 0
        self.low_updates = 0

    def reset_episode(self, num_vehicles: int) -> None:
        return None

    def _channel_onehot(self, actions: torch.Tensor) -> torch.Tensor:
        # Actions: 0=defer, odd 1,3,...,19=OL ch 0..9, even 2,4,...,20=UL ch 0..9
        ch = ((actions - 1) // 2).clamp(0, self.num_channels - 1)
        oh = F.one_hot(ch, num_classes=self.num_channels).float()
        is_ul = ((actions > 0) & ((actions % 2) == 0)).float().unsqueeze(-1)
        return oh * is_ul

    @torch.no_grad()
    def select_actions(
        self,
        observations: np.ndarray,
        action_masks: np.ndarray,
        evaluate: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        obs_t = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        mask_t = torch.as_tensor(action_masks, dtype=torch.bool, device=self.device)
        probs, _ = self.high_actor(obs_t, mask_t)
        if evaluate:
            # Masked argmax
            masked_probs = probs.masked_fill(~mask_t, -1.0)
            actions_t = masked_probs.argmax(dim=-1)
        else:
            dist = torch.distributions.Categorical(probs=probs)
            actions_t = dist.sample()

        ch_oh = self._channel_onehot(actions_t)
        low_in = torch.cat([obs_t, ch_oh], dim=-1)
        ul_scales_t, _ = self.low_actor(low_in, deterministic=evaluate)

        actions_np = actions_t.cpu().numpy().astype(np.int64)
        ul_scales_np = ul_scales_t.cpu().numpy().astype(np.float32)
        # Non-UL actions keep scale 1.0 (unused for OL/defer)
        is_ul = (actions_np > 0) & ((actions_np % 2) == 0)
        ul_scales_np = np.where(is_ul, np.clip(ul_scales_np, 0.05, 1.0), 1.0).astype(np.float32)
        return actions_np, ul_scales_np

    def observe_batch(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        ul_scales: np.ndarray,
        rewards: np.ndarray,
        next_observations: np.ndarray,
        done: bool,
        action_masks: np.ndarray,
        next_action_masks: np.ndarray,
    ) -> None:
        n = observations.shape[0]
        for i in range(n):
            idx = self._ptr
            self._obs[idx] = observations[i]
            self._next_obs[idx] = next_observations[i]
            self._mask[idx] = action_masks[i]
            self._next_mask[idx] = next_action_masks[i]
            self._act[idx] = int(actions[i])
            self._ul_scale[idx] = float(ul_scales[i])
            self._rew[idx] = float(rewards[i])
            self._done[idx] = 1.0 if done else 0.0
            self._ptr = (self._ptr + 1) % self.buffer_size
            self._size = min(self._size + 1, self.buffer_size)

        self._steps += 1
        if self._size >= max(self.warmup, self.batch_size) and (self._steps % self.update_every == 0):
            self._update()

    def _soft_update(self, src: nn.Module, dst: nn.Module) -> None:
        for p, tp in zip(src.parameters(), dst.parameters()):
            tp.data.mul_(1.0 - self.tau).add_(p.data, alpha=self.tau)

    def _update(self) -> None:
        idx = self.rng.integers(0, self._size, size=self.batch_size)
        obs = torch.as_tensor(self._obs[idx], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(self._next_obs[idx], dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(self._mask[idx], dtype=torch.bool, device=self.device)
        next_mask = torch.as_tensor(self._next_mask[idx], dtype=torch.bool, device=self.device)
        act = torch.as_tensor(self._act[idx], dtype=torch.long, device=self.device)
        ul_scale = torch.as_tensor(self._ul_scale[idx], dtype=torch.float32, device=self.device)
        rew = torch.as_tensor(self._rew[idx], dtype=torch.float32, device=self.device)
        done = torch.as_tensor(self._done[idx], dtype=torch.float32, device=self.device)

        # ---- 1. High-level Discrete SAC update ----
        alpha_h = self.log_alpha_high.exp().clamp(0.01, 1.0).detach()
        with torch.no_grad():
            next_probs, next_log_probs = self.high_actor(next_obs, next_mask)
            tq1, tq2 = self.high_critic_target(next_obs)
            min_tq = torch.minimum(tq1, tq2)
            next_v = (next_probs * (min_tq - alpha_h * next_log_probs)).sum(dim=-1)
            target_q = rew + self.gamma * (1.0 - done) * next_v

        q1_all, q2_all = self.high_critic(obs)
        q1_a = q1_all.gather(1, act.unsqueeze(-1)).squeeze(-1)
        q2_a = q2_all.gather(1, act.unsqueeze(-1)).squeeze(-1)
        hc_loss = F.mse_loss(q1_a, target_q) + F.mse_loss(q2_a, target_q)

        self.high_critic_opt.zero_grad()
        hc_loss.backward()
        nn.utils.clip_grad_norm_(self.high_critic.parameters(), 5.0)
        self.high_critic_opt.step()

        probs, log_probs = self.high_actor(obs, mask)
        with torch.no_grad():
            q1_det, q2_det = self.high_critic(obs)
            min_q = torch.minimum(q1_det, q2_det)
        ha_loss = (probs * (alpha_h * log_probs - min_q)).sum(dim=-1).mean()

        self.high_actor_opt.zero_grad()
        ha_loss.backward()
        nn.utils.clip_grad_norm_(self.high_actor.parameters(), 5.0)
        self.high_actor_opt.step()

        entropy_h = -(probs.detach() * log_probs.detach()).sum(dim=-1).mean()
        alpha_h_loss = (self.log_alpha_high.exp() * (entropy_h - self.target_entropy_high).detach()).mean()
        self.alpha_high_opt.zero_grad()
        alpha_h_loss.backward()
        self.alpha_high_opt.step()
        with torch.no_grad():
            self.log_alpha_high.clamp_(math.log(0.01), math.log(1.0))

        self._soft_update(self.high_critic, self.high_critic_target)
        self.last_high_critic_loss = float(hc_loss.item())
        self.last_high_actor_loss = float(ha_loss.item())
        self.high_updates += 1

        # ---- 2. Low-level Continuous SAC update (on UL transitions) ----
        is_ul = (act > 0) & ((act % 2) == 0)
        if int(is_ul.sum().item()) >= 8:
            obs_u = obs[is_ul]
            next_obs_u = next_obs[is_ul]
            next_mask_u = next_mask[is_ul]
            act_u = act[is_ul]
            scale_u = ul_scale[is_ul]
            rew_u = rew[is_ul]
            done_u = done[is_ul]

            ch_oh_u = self._channel_onehot(act_u)
            low_in_u = torch.cat([obs_u, ch_oh_u], dim=-1)
            alpha_l = self.log_alpha_low.exp().clamp(0.01, 1.0).detach()

            with torch.no_grad():
                # Bootstrap from high-level value of next state (consistent hierarchical Bellman target)
                np_u, nlp_u = self.high_actor(next_obs_u, next_mask_u)
                tq1_u, tq2_u = self.high_critic_target(next_obs_u)
                next_v_u = (np_u * (torch.minimum(tq1_u, tq2_u) - alpha_h * nlp_u)).sum(dim=-1)
                target_ql = rew_u + self.gamma * (1.0 - done_u) * next_v_u

            lq1, lq2 = self.low_critic(low_in_u, scale_u)
            lc_loss = F.mse_loss(lq1, target_ql) + F.mse_loss(lq2, target_ql)
            self.low_critic_opt.zero_grad()
            lc_loss.backward()
            nn.utils.clip_grad_norm_(self.low_critic.parameters(), 5.0)
            self.low_critic_opt.step()

            new_scale, new_logp = self.low_actor(low_in_u, deterministic=False)
            lq1_pi, lq2_pi = self.low_critic(low_in_u, new_scale)
            la_loss = (alpha_l * new_logp - torch.minimum(lq1_pi, lq2_pi)).mean()
            self.low_actor_opt.zero_grad()
            la_loss.backward()
            nn.utils.clip_grad_norm_(self.low_actor.parameters(), 5.0)
            self.low_actor_opt.step()

            alpha_l_loss = -(self.log_alpha_low * (new_logp.detach() + self.target_entropy_low)).mean()
            self.alpha_low_opt.zero_grad()
            alpha_l_loss.backward()
            self.alpha_low_opt.step()
            with torch.no_grad():
                self.log_alpha_low.clamp_(math.log(0.01), math.log(1.0))

            self._soft_update(self.low_critic, self.low_critic_target)
            self.last_low_critic_loss = float(lc_loss.item())
            self.last_low_actor_loss = float(la_loss.item())
            self.low_updates += 1

    def parameter_hash(self) -> str:
        h = hashlib.sha256()
        for mod in (self.high_actor, self.high_critic, self.low_actor, self.low_critic):
            for k in sorted(mod.state_dict().keys()):
                h.update(mod.state_dict()[k].detach().cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    def parameter_counts(self) -> dict[str, int]:
        def count(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters())
        return {
            "high_actor": count(self.high_actor),
            "high_critic": count(self.high_critic),
            "low_actor": count(self.low_actor),
            "low_critic": count(self.low_critic),
            "total_trainable": count(self.high_actor) + count(self.high_critic) + count(self.low_actor) + count(self.low_critic),
            "inference_only": count(self.high_actor) + count(self.low_actor),
        }

