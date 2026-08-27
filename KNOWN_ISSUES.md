# Known issues

- Qwen and GLM profiles intentionally retain unresolved pins and remain drafts.
- DS4 has verified public pins, but remains draft until a separate live
  hold/stop/start/health rollback proof is recorded.
- Cold boot has exhibited a shared-memory broadcast hang; S12 failed twice
  during boot and should not be retried without an approved investigation.
- DS4 node driver and kernel versions are skewed. This is a tracked risk, not
  a reason to upgrade yet.
- Registry digest equality is the image identity check; per-platform local
  image IDs can differ without registry drift.
- The binding capture identifies a pinned image but does not enumerate runtime
  hotfix names; none are asserted here without source evidence.
