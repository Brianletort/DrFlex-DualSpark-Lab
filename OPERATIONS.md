# Operations

Profiles are reviewed and rendered sequentially. Qualification requires
immutable model, image, runtime, and recipe pins, an explicit health
expectation, a complete tokenized operation plan, and a completed rollback
receipt. The DS4 profile stays draft until the live rollback gate is completed.
The active vLLM build observed in the pinned image is
`0.25.2.dev0+g752a3a504.d20260714`; this describes the capture and is not the
immutable runtime source revision.

## DS4 rollback runbook

1. Obtain the approved HA hold and confirm the change window. Do not stop
   anything before the hold is active.
2. Connect only through the approved placeholder aliases:
   `<head-ssh-alias>` and `<worker-ssh-alias>`.
3. Stop the service through the approved service control, then verify both rank
   containers are gone. If either rank remains, retain the HA hold and stop.
4. Because the system service skips startup while the hold exists, launch the
   pinned recipe manually under the hold using `<pinned-recipe-path>` and
   `<rollback-image-digest>`.
5. Poll health at bounded intervals (for example, no more than 30 attempts
   with a 10-second interval), and verify HTTP health, model ID
   `deepseek-v4-flash-0731`, and both ranks while the hold remains active.
6. Remove the hold only after both ranks and the expected model identity are
   healthy, then hand control back to the service/watchdog.
7. Start the stack service/watchdog and verify its service and timer state,
   health, expected model ID, and both ranks.
8. If the transition fails, immediately restore the HA hold, stop the stack,
   and escalate. Never bypass the hold to force a start.

This is a procedure only; no rollback proof has been performed here.

Before any future operational integration, confirm node identity and access
controls out of band, record rollback intent, and review rendered commands.

## Local orchestration inventory

Copy `inventory.example.yaml` to the gitignored `inventory.yaml`, set its mode
to `0600`, and replace only the local RoCE interface placeholders. SSH targets
and the API base URL are resolved from the named environment variables; never
put their values in a profile, inventory example, command plan, receipt, issue,
or commit. When directories are omitted, state and artifacts resolve beneath
the applicable XDG state and data locations.

The loader rejects unknown fields, unresolved environment variables, unsafe
targets, controls, traversal, symlinks, wrong ownership, and group/world-
accessible inventory files. It opens inventory once with no-follow semantics.
State and artifact paths must be absolute, normalized, owned private
directories. `allowed_profile_root` bounds canonical activation and rollback
profile paths.
OpenSSH strict host-key checking remains enabled. Establish approved host keys
and non-interactive least-privilege sudo out of band. The CLI does not provide
password automation, cannot satisfy interactive sudo, and never weakens sudo.

## Review and execution

All mutating commands are reviews unless `--execute` is explicit:

```text
labctl preflight PROFILE --inventory inventory.yaml
labctl fetch PROFILE --inventory inventory.yaml
labctl activate PROFILE --inventory inventory.yaml
labctl stop PROFILE --inventory inventory.yaml
labctl rollback --inventory inventory.yaml
```

Dry-runs print ordered phases and safety gates without resolving targets in
output, creating locks or files, launching processes, or opening connections.
Only immutable qualified or promoted profiles may be fetched, activated, or
selected for rollback. Drafts remain available for validation, rendering,
inspection, and preflight.

Activate, stop, and rollback dry-runs include the same automatic preflight
performed by their execute path: all remote probes, the preflight HTTP gate,
then every lifecycle command and repeated hold check. Execution and rendering
consume one shared ordered step representation, and each remote step includes
the same argv fingerprint in dry-run output.

Read-only plan entries are typed probes using the fixed probe helper and
kind-specific flags. Mutation entries are typed, allowlisted scripts beneath
the fixed libexec root. Shells, interpreters, sudo, `-c`, arbitrary executable
paths, metacharacters, redirections, and service/package/container mutation in
read-only phases are rejected.

Every probe emits exactly one JSON object line. Unknown keys, extra lines,
wrong types, false gates, mismatched pins, and wrong model IDs fail. Preflight
proves architecture, configured interfaces, positive disk/memory capacity,
hold, rank presence, current model identity, exact pins, and direct
non-redirected API reachability at the configured origin/path/status. It does
not require the target model before activation. Parsed evidence is retained in
state. Its receipt is bound to the profile and to an inventory digest covering
normalized inventory plus resolved targets, API URL, interfaces, and
operational settings, and expires after the configured short TTL.
Activation consumes that state through legal transitions, rechecks hold under
the stable exclusive lock before mutation and after material phases, proves
both ranks absent, starts and verifies worker before leader, then polls the
configured API endpoint for the exact HTTP status and model ID. Command success
alone can never record healthy.

State, fetch manifests, and receipt metadata are stored atomically. Receipt
references are relative opaque IDs; command output is chunk-drained with fixed
retention and deterministic truncation markers. The executor uses nonblocking
pipes, process groups, monotonic command/drain deadlines, and group
terminate/kill escalation. State, lock, output, and manifest operations use
stable private directory descriptors and descriptor-relative no-follow opens.
Configured targets, separately parsed SSH users/hosts, and API values are
redacted. `status` and `logs` are lock-free read-only operations:

Manifest publication writes an exclusive private temporary file in the same
opened artifact directory, fsyncs it, atomically replaces the final receipt,
then fsyncs the directory. Activation remains `verifying` until its success
manifest is durable. Any later state failure best-effort atomically replaces
that receipt with a failed outcome before failed state is persisted.

```text
labctl status PROFILE --inventory inventory.yaml
labctl logs PROFILE --inventory inventory.yaml --rank node-0
```

On failure, leave the HA hold in place and inspect the redacted receipts. Never
delete or rewrite failed state to force progress. Failed or interrupted states
block preflight. After ranks and hold are checked out of band, explicitly
acknowledge unknown rank state:

```text
labctl recover --inventory inventory.yaml --acknowledge-unknown-rank-state
```

Then run preflight and review a new dry-run. Escalate any partial stop or
one-rank condition; the CLI never claims success for either. Rollback dry-run
reads state and the canonical target without resolving connection environment,
and refuses missing, symlinked, drifted, draft, or changed targets.

Operation-plan fields are context-bound: each field has an exact ordered set of
probe or mutation kinds, each node-scoped command must name the matching
`node-0` or `node-1`, and duplicates/swaps are rejected. Probe flags are
kind-specific; interfaces are safe identifiers and log counts are bounded.
Fetch pin probes and mutation commands must carry the profile's exact immutable
revision and image digest.

Executed activation/stop failures invalidate preflight and persist `failed`
even when failure occurs during status, log, or fresh-hold checks before the
first mutation. Rollback acquires the same operation lock before reading source
state and holds it through target resolution, preflight, and activation while
checking that source revision/run/profile identity did not race.

Expected inventory, profile, state, executor, and filesystem failures are
reported by the CLI as concise redacted nonzero errors. Runtime objects are
constructed inside command error boundaries; expected failures do not expose
tracebacks or resolved user/host/API values.
