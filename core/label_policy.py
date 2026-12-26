"""Policy priors, not learned probabilities. Preserve legacy route multipliers."""
from typing import NamedTuple


class Prior(NamedTuple):
    severity: float
    multiplier: float


POLICY = {
    "conflict": Prior(.90, 1),
    "terrorism": Prior(.95, 1.05),
    "sanctions": Prior(.55, .75),
    "protest": Prior(.40, .65),
    "disaster": Prior(.70, .85),
    "safe": Prior(.05, .10),
    "unclassified": Prior(.30, .50),
    "military": Prior(.30, .50),
    "cyber": Prior(.30, .50),
    "diplomacy": Prior(.30, .50),
    "shipping": Prior(.30, 1),
    "piracy": Prior(.70, 1),
    "airspace": Prior(.55, 1),
    "port_closure": Prior(.55, 1),
    "border_disruption": Prior(.55, 1),
    "infrastructure": Prior(.55, 1),
    "maritime": Prior(.55, 1),
    "instability": Prior(.55, 1),
}
POLICY["sanction"] = POLICY["sanctions"]
POLICY["airspace_restriction"] = POLICY["airspace"]
