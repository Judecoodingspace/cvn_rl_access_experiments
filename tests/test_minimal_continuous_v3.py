"""Targeted tests for changed physical action semantics and safe manual boundaries."""
import subprocess
import sys
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import torch

from cvn_rl.experiments.r5c1_framework_v1.schemas import DecisionContext, ActionProposal, CompletedTransition, frozen
from cvn_rl.experiments.r5c1_framework_v3.protocol import specification
from cvn_rl.experiments.r5c1_framework_v3.learners import HARLearner, ProposedLearner, piecewise
from cvn_rl.experiments.r5c1_framework_v3.monitor import pid_alive


def ctx(row='B1'):
    local = np.ones(11, bool); nominal = np.zeros(21, bool); nominal[0] = True; nominal[2::2] = True
    x = np.zeros(54 if row == 'B1' else 88, np.float32)
    x[10:20] = .8
    return DecisionContext(0, 201, 1, 6000, frozen(x), frozen(nominal), frozen(local),
                           frozen(np.zeros(10, bool)), True, frozen(np.full(10, .01)))


def test_har_fraction_decode_and_raw_target_are_not_mw():
    a = HARLearner(66229211, 0, specification()['recipe'])
    c = ctx(); a.eval_mode = True; a.behavior_phase = 6000
    with patch.object(a.har, 'nearest', return_value=3), patch.object(a.har, 'decode', return_value=torch.tensor([.4])):
        p = a.select(c)
    assert np.isclose(p.power_mw, .004)
    tr = CompletedTransition(0, c, p, .1, c, False)
    a.eval_mode = False; a.observe(tr)
    assert np.isclose(a.raw[-1].proposal.power_mw, .4)
    assert np.isclose(a.replay[-1].proposal.power_mw, .004)
    assert a.replay[-1].proposal.latent is p.latent


def test_ddqn_warmup_soft_target_and_replay_masks():
    a = ProposedLearner(66229211, 'B2', specification()['recipe']); c = ctx('B2')
    p = ActionProposal(0, .0085, 2)
    for _ in range(128): a.observe(CompletedTransition(0, c, p, .1, c, False))
    for online, target in zip(a.core.q_net.parameters(), a.core.target_net.parameters()):
        online.data.fill_(1); target.data.zero_()
    with patch.object(a.core, '_update_network') as update:
        a.learn(996); update.assert_not_called()
        a.learn(1000); update.assert_called_once()
    assert all(torch.allclose(p, torch.full_like(p, .005)) for p in a.core.target_net.parameters())
    assert np.array_equal(a.core.replay.data[-1].next_action_mask, c.mask)


def test_short_schedules_and_manual_80k_rejected():
    spec = specification()
    assert piecewise(50000, spec['recipe']['B1']['noise_SD_knots']) == .02
    assert piecewise(80000, spec['recipe']['proposed_shared']['epsilon_knots']) == .02
    p = subprocess.run([sys.executable, 'scripts/r5c1_minimal_continuous_v3.py', 'run', '--until', '80000'], capture_output=True, text=True)
    assert p.returncode == 2 and 'invalid choice' in p.stderr


def test_monitor_checks_process_without_signalling_it():
    import os
    assert pid_alive(os.getpid())
    assert not pid_alive(2147483647)
