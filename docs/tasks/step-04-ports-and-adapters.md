# Step 4: Ports and adapters

## Goal
Define the interfaces to the outside world and the first concrete adapters, so
services in step 5 can run against real Ollama or recorded answers.

## Read first
- docs/design/technical-implementation.md: "Ports and adapters", "DHT keys,
  heartbeats and expiry"

## Create
- src/guthi/ports/: ModelServer, Registry, Transport, Embedder, Clock, with the
  exact signatures in "Ports and adapters".
- adapters/model_server/ollama_model_server.py: httpx calls to Ollama
  (POST /api/chat with stream false, think false for qwen3, options temperature 0
  and num_predict; GET /api/ps; POST /api/pull).
- adapters/model_server/replay_model_server.py: recorded answers from a dict or
  file; waits compute_s x speed factor on the Clock. Used by tests and simulation.
- adapters/registry/in_memory_registry.py: dict-based, same expiry rules, uses a Clock.
- adapters/transport/http_transport.py: one shared httpx.AsyncClient.
- adapters/embedder/sentence_transformer_embedder.py: all-MiniLM-L6-v2 on CPU,
  called through asyncio.to_thread.
- adapters/clock/system_clock.py.

## Out of scope
Hivemind (step 6), emulated transport (step 7), simulated clock (step 10).

## Done when
- Each adapter has a small test; Ollama tests are marked @pytest.mark.ollama.
- In-memory registry expiry is tested with a fake clock.
- All checks pass.
