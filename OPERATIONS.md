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
targets, controls, traversal, and group/world-accessible inventory files.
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

Preflight is read-only on both nodes and must prove architecture, configured
interfaces, parseable capacity, active HA hold, ports/health reachability, and
rank/model identity. Activation captures bounded status and logs, proves both
ranks absent, starts the worker before the leader, then proves model identity
and both ranks before recording healthy state. Stop and activation fail closed
unless the remote hold has already been confirmed.

State and receipt metadata are stored atomically in the configured state
directory. Command outputs are bounded and configured targets and API values
are redacted. `status` and `logs` are lock-free read-only operations:

```text
labctl status PROFILE --inventory inventory.yaml
labctl logs PROFILE --inventory inventory.yaml --rank node-0
```

On failure, leave the HA hold in place and inspect the redacted receipts. Never
delete or rewrite failed state to force progress. Resolve the reported rank,
hold, timeout, pin, or model-identity gate, run preflight again, and review a
new dry-run. Escalate any partial stop or one-rank condition; the CLI never
claims success for either.
