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
- The pinned image observation included these runtime hotfix names:
  `hotfix-encoding-dsv4-issue21.py`, `hotfix-dsv4-issue55-tool-truncation.py`,
  `hotfix-nvfp4-ds-mla-issue22.sh`, `hotfix-gb10-spin-wait.sh`,
  `hotfix-dsv4-mtp-buffer-50312.sh`, `hotfix-dsv4-adaptive-topk-50004.sh`,
  `hotfix-dsv4-skip-topk-49486.sh`, `hotfix-dsv4-dense-prefill-indexer-48407.sh`,
  `hotfix-dsv4-skip-empty-c128-48957.sh`, `hotfix-dsv4-flashmla-workspace-50298.sh`,
  `hotfix-dsv4-grammar-advance.sh`.
- Optional or conditional gates observed were
  `hotfix-dsv4-issue31-v2-thinking-budget-gpu.py`,
  `hotfix-vllm-redact-api-key-log.sh`, `hotfix-dsv4-issue27-partial-prefill-concurrency.py`,
  `hotfix-dsv4-issue43-decode-fairness-and-diag.py`,
  `hotfix-dsv4-issue26-hybrid-swa-min.py`, suppression-stops, and
  assistant-final hotfixes. Names only are recorded; no source is copied.
