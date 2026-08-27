# Operations

Profiles are reviewed and rendered sequentially. Qualification requires
immutable model, image, runtime, and recipe pins, an explicit health
expectation, and a completed rollback receipt. The DS4 profile stays draft
until the live rollback gate is completed.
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
