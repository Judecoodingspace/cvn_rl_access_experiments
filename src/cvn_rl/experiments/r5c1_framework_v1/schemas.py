from dataclasses import dataclass
import numpy as np


def frozen(a):
    a = np.array(a, copy=True)
    a.flags.writeable = False
    return a


@dataclass(frozen=True)
class MeasurementView:
    t: int
    cutoff: int
    features: np.ndarray
    idle_history: np.ndarray
    amplitude_history: np.ndarray
    prior_cqi: np.ndarray
    sensing_idle: np.ndarray
    cap_mw: np.ndarray
    rho: np.ndarray


@dataclass(frozen=True)
class DecisionContext:
    vehicle: int
    t: int
    active_index: int
    global_controlled: int
    observation: np.ndarray
    mask: np.ndarray
    local_mask: np.ndarray
    sensed_busy: np.ndarray
    has_queue: bool
    cap_mw: np.ndarray


@dataclass(frozen=True)
class ActionProposal:
    channel: int = -1
    power_mw: float = 0.0
    action: int = 0
    latent: np.ndarray | None = None


@dataclass
class CompletedTransition:
    vehicle: int
    context: DecisionContext
    proposal: ActionProposal
    reward: float
    next_context: DecisionContext
    terminal: bool
    executed_power_mw: float = 0.0
    power_clipped: bool = False


@dataclass
class PendingTransition:
    vehicle: int
    context: DecisionContext
    proposal: ActionProposal
    reward: float
    executed_power_mw: float = 0.0
    power_clipped: bool = False

    def complete(self, next_context, terminal=False):
        return CompletedTransition(self.vehicle, self.context, self.proposal,
                                   self.reward, next_context, terminal, self.executed_power_mw, self.power_clipped)
