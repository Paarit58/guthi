# Step 12: Research-layer hooks

## Goal
Prepare the code so coverage-aware placement can be added without changing
services, using skill profiles measured from traces.

## Read first
- docs/design/how-it-works.md: "MVP now vs research layer later"
- docs/design/technical-implementation.md: "Placement and repair on the
  coordinator" (CoveragePolicy), "Benchmarks, traces and skill profiles"

## Create
- domain/models/skill_profile.py: per expert type, one bit per calibration
  question, plus helpers: accuracy, overlap between two types, coverage of a set.
- evaluation/skill_profile_builder.py and cli/skills_command.py (guthi skills
  build): build profiles from the default variants' traces and write them to
  catalogue/skills/<type>.json; the coordinator can publish them under
  skills/<type> in the DHT.
- SwarmState carries skill profiles and per-node reliability as optional inputs
  (GapFillingPolicy and RandomPolicy ignore them).
- domain/placement/coverage_policy.py: a stub that implements the interface and
  raises NotImplementedError, with a docstring describing reachable coverage.

## Done when
- Skill profiles exist for all MVP experts; accuracy and overlap helpers are tested.
- Swapping the placement policy in the scenario file is the only change needed to
  try a new policy. All checks pass.
