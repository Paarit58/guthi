"""Coverage-aware placement (research layer): a stub with the shared policy interface.

It will maximise reachable coverage: for users in each region, weighted by demand, the
chance that at least one expert they can reach in time, on a node that is online, answers
correctly:

    RC(P) = sum over regions r of w_r * (1 / |Q|) * sum over questions q of
            [1 - product over (n, t) in R_P(r) of (1 - a_n * c_t(q))]

- w_r: share of demand from region r; Q: the calibration questions.
- R_P(r): (node, type) pairs in plan P a user in region r reaches within the expert budget.
- a_n: node n's reliability (share of time online); c_t(q): 1 if type t answered q
  correctly (its skill profile, SwarmState.skill_profiles), else 0.

Greedy: repeatedly add the (node, type) pair with the best coverage gain per GB until
nothing fits or nothing gains, keeping the two-combiner rule; replace the plan only if RC
improves by at least 1 point, changing at most 20% of nodes per round.
"""

from guthi.domain.catalogue.expert_catalogue import ExpertCatalogue
from guthi.domain.models.node_profile import NodeProfile
from guthi.domain.models.placement_plan import Assignment
from guthi.domain.placement.fit_checker import FitChecker
from guthi.domain.placement.placement_policy import SwarmState


class CoveragePolicy:
    """Implements the PlacementPolicy interface; the rule itself comes after step 12."""

    name = "coverage"

    def __init__(
        self, catalogue: ExpertCatalogue, fit_checker: FitChecker, combiners_required: int = 2
    ) -> None:
        self._catalogue = catalogue
        self._fit_checker = fit_checker
        self._combiners_required = combiners_required

    def assign_joining_host(self, host: NodeProfile, swarm: SwarmState) -> Assignment | None:
        """Not implemented yet: needs skill profiles and reliability in SwarmState."""
        raise NotImplementedError("coverage-aware placement is the research layer")

    def rebalance(self, swarm: SwarmState) -> list[Assignment]:
        """Not implemented yet: the periodic greedy replan."""
        raise NotImplementedError("coverage-aware placement is the research layer")
