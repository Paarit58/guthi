"""Every log event name in one place: lowercase, dotted, area.object.action."""

NODE_STARTED = "node.runtime.started"
NODE_STOPPED = "node.runtime.stopped"
NODE_ROLES_RESOLVED = "node.roles.resolved"
NODE_HARDWARE_PROFILED = "node.hardware.profiled"
NODE_LOOP_FAILED = "node.loop.failed"

COORDINATOR_HOST_JOINED = "coordinator.host.joined"
COORDINATOR_HOST_DEPARTED = "coordinator.host.departed"
COORDINATOR_PLAN_PUBLISHED = "coordinator.plan.published"
COORDINATOR_ASSIGN_FAILED = "coordinator.assign.failed"

HOST_EXPERT_LOADED = "host.expert.loaded"
HOST_EXPERT_UNLOADED = "host.expert.unloaded"
HOST_JOIN_FAILED = "host.join.failed"
HOST_REQUEST_DROPPED = "host.request.dropped"
HOST_REQUEST_ANSWERED = "host.request.answered"

CLIENT_QUESTION_ANSWERED = "client.question.answered"
CLIENT_EXPERT_FAILED = "client.expert.failed"
CLIENT_EXPERT_RETRIED = "client.expert.retried"
CLIENT_COMBINER_FAILED = "client.combiner.failed"
CLIENT_ANNOUNCEMENT_SKIPPED = "client.announcement.skipped"
