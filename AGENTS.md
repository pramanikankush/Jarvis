# Jarvis repository guide

## Rules

**Keep the docs current.** Before finishing a task, check the `Update when` column below and update each file whose trigger fired in the same change. Record verified facts and mark the rest `Unknown` or `Needs verification`. Resolve contradictions between the docs and code before finishing.

Keep credentials in local configuration or the deployment environment, as described in the [README security section](README.md#security).

## Files

| File | Read when | Update when |
| --- | --- | --- |
| [PROJECT.md](PROJECT.md) | Establishing purpose, scope, or status. | Purpose, scope, or status changes. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Changing boundaries, integrations, data flow, or shared components. | A component, boundary, integration, or flow changes. |
| [TASKS.md](TASKS.md) | Continuing tracked work. | Tracked work starts, blocks, or finishes. |
| [MEMORY.md](MEMORY.md) | Checking durable project conventions or findings. | A durable finding is verified or becomes stale. |
| [DECISIONS.md](DECISIONS.md) | Changing settled behavior. | A project decision is accepted, revised, or reversed. |
| [QUALITY.md](QUALITY.md) | Choosing verification or reporting completion. | A verification command or CI check changes. |
| [WORKFLOW.md](WORKFLOW.md) | Setting up locally or preparing a change or release. | Local setup, CI triggers, or the release process changes. |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Diagnosing a known failure. | A diagnosis and recovery are verified. |
