# Step 2: Domain models, catalogue and settings

## Goal
Define the data every other part uses, load the expert catalogue, and load
validated node settings from YAML.

## Read first
- docs/design/how-it-works.md: "The expert catalogue and expert vectors",
  "The DHT noticeboard", "All parameters"
- docs/design/technical-implementation.md: "Data models", "Configuration and CLI",
  "Repository structure", "Code conventions"

## Create
- src/guthi/domain/models/: every model in the "Data models" section of the
  technical doc: identifiers, node_profile, expert_type, expert_announcement,
  placement_plan (with `missing`), demand_stats, question, answer (with
  AnswerMethod). trace_record.py comes in step 8, skill_profile.py in step 12.
- All models are frozen pydantic v2 models; those published to the DHT have
  schema_version.
- src/guthi/domain/catalogue/expert_catalogue.py: ExpertCatalogue built from a
  list of ExpertType; lookups by id, experts, combiners, smallest memory needed.
  No file reading here.
- src/guthi/domain/catalogue/expert_prompt.py: the expert system prompt from the
  technical doc ("Combining on the client").
- src/guthi/config/node_settings.py, scenario_settings.py, settings_loader.py:
  pydantic-settings, YAML files, env prefix GUTHI_ (nested fields with __).
  Fields and defaults exactly as configs/node.example.yaml in the technical doc.
  The loader also reads catalogue/experts.yaml into ExpertType objects.
- catalogue/experts.yaml with the 5 MVP types (general, math, code, medical,
  combiner) and the models from how-it-works.md.
- catalogue/examples/*.txt: 50 example questions per expert type (varied,
  realistic, not copied from benchmark test sets).
- configs/node.example.yaml.

## Out of scope
Any decision logic, networking, Ollama.

## Done when
- Unit tests: models validate and reject bad input (negative memory, empty id);
  the catalogue loads all 5 types; settings load from YAML and env overrides work.
- All checks from step 1 pass.
