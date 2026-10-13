# GPU smoke ordering implementation plan

**Goal:** Complete PR review checks → generate manual GPU prompt → accept maintainer result → add `ready` only on pass.

**Architecture:** Listen for successful completion of TAPID PR Review. Match its run URL to the latest combined review status on each open PR's current SHA, rather than relying on workflow_run.pull_requests (empty for the private-fork runs). Serialize GPU mutations per PR. Keep trusted helpers on github.workflow_sha and execute no PR code in privileged jobs.

**Tech stack:** GitHub Actions, Bash/gh, Python, pytest.

- [x] Replace label prerequisite tests with automatic-request tests: exact SHA, successful latest review from completed run, no duplicate pending/success prompt, no label requirement for result, invalid actors/commands/stale results rejected.
- [x] Run tests and confirm failures reflect the old order.
- [x] Update pure gate helper, completion-triggered prompt workflow, result workflow, and review success message. Clear `ready` on PR updates; add it only after accepted GPU success. Recheck head before mutations.
- [x] Add mocked-gh workflow execution tests for automatic prompts, passing/failing results, stale head, duplicate requests and invalidation. Update CI documentation.
- [x] Run the full four CI test modules, Bash syntax checks, workflow validation and diff checks; review changes and fix findings.
- [ ] Commit the verified changes and create a reviewable PR against vllm_qwen3-6-27B_dev.
