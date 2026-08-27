# Operations

Profiles are reviewed and rendered sequentially. Qualification requires
immutable model, image, runtime, and recipe pins, an explicit health
expectation, and a completed rollback receipt. The DS4 profile stays draft
until the live rollback gate is completed.

## DS4 rollback runbook

1. Obtain the approved HA hold and confirm the change window. Do not stop
   anything before the hold is active.
2. Connect only through the approved placeholder aliases:
   `<head-ssh-alias>` and `<worker-ssh-alias>`.
3. Stop the service through the approved service control, then verify both rank
   containers are gone. If either rank remains, retain the HA hold and stop.
4. Remove the hold only when the rollback target is ready to start.
5. Start the rollback target and poll health at bounded intervals (for
   example, no more than 30 attempts with a 10-second interval).
6. Verify HTTP health, model ID `deepseek-v4-flash-0731`, and both ranks.
7. Retain the HA hold and escalate on any failed or timed-out check. Never
   bypass the hold to force a start.

This is a procedure only; no rollback proof has been performed here.

Before any future operational integration, confirm node identity and access
controls out of band, record rollback intent, and review rendered commands.
