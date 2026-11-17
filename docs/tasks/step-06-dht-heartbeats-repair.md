# Step 6: Hivemind DHT, heartbeats and repair

## Goal
Nodes find each other through a real DHT, keep their entries fresh, and the
coordinator detects departed hosts and repairs gaps.

## Read first
- docs/design/how-it-works.md: "The DHT noticeboard", "Life of the swarm" (D, E)

## Create
- adapters/registry/hivemind_registry.py: wraps hivemind.DHT; put stores with
  subkey and expiration time; get returns unexpired subkeys; blocking calls via
  asyncio.to_thread. Bootstrap from configured addresses.
- services/host/heartbeat_publisher.py: posts experts/<type>/<node_id> every 5 s
  (expires 15 s) and nodes/<node_id> every 10 s (expires 30 s).
- services/coordinator/membership_monitor.py: reads nodes/* every 10 s; a host
  missing from the list is departed; calls RepairPlanner; sends POST /v1/assign;
  re-posts the plan (every 30 s, expires 120 s).
- Host plan watcher: hosts read the plan every 15 s and apply changes not yet
  applied (safety net for a failed /v1/assign).
- Clients post stats/<node_id> every 30 s (expires 90 s).
- Coordinator posts its address under coordinator every 10 s.
- Key names exactly as in how-it-works.md.

## Out of scope
Multiple coordinators, coordinator takeover, crossing home routers.

## Done when
- Integration test (marked dht): 1 coordinator + 3 nodes on localhost with
  Hivemind find each other; stopping a host's process makes the coordinator
  detect it within 40 s and reassign its expert when it was the region's only copy.
- Unit tests for the heartbeat timing and plan watcher with a fake clock.
- All checks pass on Linux and macOS (Windows if hivemind installs there).
