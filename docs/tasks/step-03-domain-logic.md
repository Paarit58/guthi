# Step 3: Domain logic

## Goal
Implement every decision rule of the MVP as pure, tested functions and classes.

## Read first
- docs/design/how-it-works.md: "Life of the swarm" (C and E, including the fit
  check), "Life of a question" (steps 1, 2, 4), "Combining", "All parameters"
- docs/design/technical-implementation.md: "Routing on the client", "Combining on
  the client", "Placement and repair on the coordinator"

## Create (src/guthi/domain/...)
- routing/expert_matcher.py: ExpertMatcher. Input: a question vector and expert
  vectors. Output: cosine similarity per expert type. Never the combiner type.
- routing/expert_selector.py: ExpertSelector with two rules chosen by a setting:
  ratio (score >= ratio x best, default 0.8) and gap (score >= best - gap,
  default 0.05). Keep at most 3; add general if fewer than 2.
- routing/latency_estimator.py: delay + (queue + 1) x avg_answer_tokens / tokens_per_s.
- routing/host_selector.py: HostSelector. For each type, the host with the lowest
  estimate within the expert time budget (deadline - combiner reserve) and not in
  the penalty box. Missing-type rule: drop a type with no host in budget; if fewer
  than 2 types remain, add the next best-scoring type with a host (general first);
  if none, raise NoHostAvailableError.
- placement/placement_policy.py: PlacementPolicy protocol and SwarmState, as in
  the technical doc.
- placement/fit_checker.py: memory and speed check (speed scaled by model size;
  budget = expert time budget for experts, combiner reserve for combiners).
- placement/gap_filling_policy.py: combiners first (until 2), then the first type
  missing in the region (catalogue order) that fits, then the highest demand per
  copy; largest variant that fits; None if nothing fits. Types that no host in a
  region can run are listed in plan.missing.
- placement/random_policy.py: random type that fits, seeded generator.
- placement/repair_planner.py: act only if the departed host held the region's
  only copy; a fitting host in the same region first, then the nearest region by
  the delay table; otherwise mark the type missing.
- combining/answer_extractor.py: final number or option, rules from the technical doc.
- combining/agreement_checker.py: equal extracted values, or (no value) every pair
  has similarity > 0.9.
- combining/combine_decision.py: timeout / direct / agreed / combined, and the
  fallback choice if the combiner fails.
- combining/combiner_prompt.py: the exact combiner prompt from how-it-works.md.
- errors.py: NoHostAvailableError, DeadlineExceededError, ExpertNotLoadedError.

## Rules
Pure and synchronous. No I/O. Randomness only via a passed-in numpy Generator.

## Done when
- Tests first, at least one per rule and edge case, including: two specialists
  selected for a mixed question; general added when only one matches; ratio and
  gap rules give different selections on close scores; a host over budget is
  skipped; a type with no host is replaced by the next best; a slow CPU host gets
  no assignment; medical is marked missing in a region of small hosts; the
  combiner is placed first; gaps are filled before extra copies; repair uses the
  nearest region when the home region has no fitting host; agreement skips the
  combiner.
- Coverage of src/guthi/domain at least 80%.
- All checks pass.
