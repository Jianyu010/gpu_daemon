# TAPID pull request CI

TAPID pull requests use three merge gates:

1. **Architecture checks** run for every opened, updated, reopened, or ready-for-review PR. The workflow checks out the base branch's trusted source-contract scripts and runs them against the PR source snapshot. It publishes the `TAPID Architecture + Codex` commit status.
2. **Codex code review** is evaluated after architecture checks pass. By default the workflow waits for the connected integration to review that exact head commit and evaluates its summary and inline findings. Automatic integration reviews may start alongside the architecture job; the combined gate requires both to pass. P0/P1 findings and findings without a `[P0]`–`[P3]` severity or equivalent Codex severity badge fail this gate; P2/P3 findings are allowed and remain visible on the PR. The same `TAPID Architecture + Codex` status passes only after both stages pass.
3. **Local Codex GPU smoke** is requested automatically after the `TAPID PR Review` workflow completes successfully (the three job checks and `TAPID Architecture + Codex` are passing). A `workflow_run` follow-up finds open PRs whose latest current-head review status points to that completed run, then posts the ready-to-paste prompt for the maintainer's local Codex session. It sets `TAPID GPU smoke` pending. Applying `ready` does not trigger a test.
4. **Manual result reporting** happens when the maintainer posts `TAPID_GPU_RESULT pass <sha>`, `TAPID_GPU_RESULT fail <sha>`, or `TAPID_GPU_RESULT error <sha>` on the PR. The result workflow accepts only a maintainer/admin report for the exact current head SHA, with a passing review gate and a pending GPU request. It publishes `TAPID GPU smoke`; a pass automatically adds `ready`, while a fail/error removes it. New commits clear stale `ready` labels and must pass review and GPU smoke for their own SHA.

The order is: **review checks pass → GPU prompt → manual smoke run → manual result → automatic `ready` on pass**. Duplicate completion events do not repost prompts or reset pending/passing GPU results. To retry a failed GPU run, rerun the successful PR-review workflow; the follow-up reuses the prompt for that SHA and opens a new pending request.

## Repository setup

Connect this repository in [Codex Code Review settings](https://chatgpt.com/codex/cloud/settings/code-review). Enable automatic review for **all PRs**, including developer PRs, and choose the review trigger that includes new commits. These settings live outside GitHub Actions; workflow files cannot enable them. No OpenAI API key is needed. The workflow needs the reviewer's GitHub login; set repository variable `TAPID_CODEX_REVIEWER` if it differs from `chatgpt-codex-connector[bot]`.

Codex rejects `@codex review` comments from `github-actions[bot]` with an account-connection message. The default workflow therefore observes integration reviews and posts a waiting/setup message instead of an ineffective bot request. Existing/reopened PRs may need a maintainer with a connected Codex account to comment exactly `@codex review`; rerun the workflow if its wait already timed out.

Add a repository label named `ready`; it represents a passing manual GPU result. Optionally set repository variable `TAPID_GPU_MAINTAINER` to change the prompt recipient (default `Jianyu010`). Configure branch protection or a ruleset to require both `TAPID Architecture + Codex` and `TAPID GPU smoke`; this makes the maintainer's local GPU result a merge gate. GitHub branch protection is repository configuration and cannot be enabled by these workflow files alone.

GitHub evaluates `pull_request_target` workflow definitions from the base branch. These gates become active for other PRs only after the workflow files have landed on the repository's base branch.

Fork source inspection runs in a separate job with only `contents: read`. Checkout explicitly opts into static fork inspection and fetches the base repository's `refs/pull/<number>/head` reference, so private forks need no additional access token. The job verifies that the fetched SHA matches the triggering event. It persists no credentials and executes only the base branch's trusted contracts; the copied contract directory is replaced completely so a PR cannot inject extra executable checks. Status updates and GPU prompt/result handling run in separate jobs with write permissions and no fork checkout.

Codex may complete a clean review without submitting a PR review object. In that case the gate accepts only the configured bot's completed Code Review summary for this head plus its thumbs-up reaction on the PR or a maintainer review-request comment at or after completion; GitHub must resolve the abbreviated summary commit to the exact head SHA. A running summary, stale reaction, security-only summary, or another user's reaction cannot pass the gate. Submitted reviews still take precedence and their P0/P1 or unclassified findings block it.

GitHub's Codex integration cannot start a job inside your local Codex session, so this flow deliberately hands the final stage to you: copy the prompt from the PR comment into local Codex, let it use `gpu_node`, review its evidence, then post the exact result command. No self-hosted GitHub runner or OpenAI API key is needed for this local GPU stage. The prompt is generated automatically after the prerequisite checks pass; Codex execution remains a local, maintainer-controlled action.

The prompt asks Codex to verify the exact PR SHA, use four GPUs with `ARCH=sm_89`, and run every CUDA command through the existing `gpu run` reservation wrapper. It forbids code edits, commits, and pushes. Only report `pass` if all requested commands ran successfully; use `fail` for a test failure and `error` for infrastructure or reservation problems.

## Local verification

The trace-capacity contract supports two source layouts. Legacy profilers must
use a literal that matches every `N_TRACE` definition. ABI-aware profilers must
read `Abi.trace_capacity`; the trusted parser checks the native export's index,
the Python index declaration, the accessor's stale-library and invalid-capacity
guards, and the capacity passed to `read_trace`. It parses Python with `ast`
without importing PR modules. A missing assignment reports a diagnostic instead
of silently exiting in a `grep` pipeline. The Phase 3C fallback also uses grep's
`--exclude` rather than passing ripgrep's `--glob` option to grep.

Run the positive and negative regressions without CUDA:

```sh
python3 -m pytest -q tests/ut/python/test_ring_capacity_contract.py \
  tests/ut/python/test_phase3c_grep_fallback.py \
  tests/ut/python/test_architecture_lint_isolation.py
```

For a stacked PR, a head-local lint pass does not prove that the online trusted
check will pass. Use the exact revision shown by the Actions log's **Checkout
trusted base tools** step to run `scripts/ci/run_architecture_lints.sh` against
the exact PR head in a separate checkout. Changes to trusted contracts must land
on the default branch before online checks use them. Rerunning an old workflow
keeps its original trusted revision; a new PR event is needed to pick up a merged
contract update. This update does not change the configured reviewer, the
current-head review requirement, or the local GPU result requirement.

Run the pure gate and workflow contract tests with:

```sh
python3 -m pytest -q -p no:cacheprovider \
  tests/ut/python/test_architecture_lint_isolation.py \
  tests/ut/python/test_codex_review_gate.py \
  tests/ut/python/test_gpu_ready_gate.py \
  tests/ut/python/test_gpu_smoke_flow.py \
  tests/ut/python/test_tapid_ci_workflow_contract.py
```

The architecture workflow invokes `scripts/ci/run_architecture_lints.sh` with a checked-out PR directory. It copies source files into a temporary directory and replaces the PR's source-contract scripts with the base branch versions before running them.

Trusted CI helpers are checked out at `github.workflow_sha`, the exact trusted revision hosting the running workflow. PR event payloads can retain an older `base.sha` after a base-branch merge; using that field can silently run obsolete gate scripts.

The GPU workflows read `commits/<head-sha>/status` and validate the combined response's top-level `sha` before checking individual contexts. GitHub's status entries do not contain their own SHA. Both workflows need `pull-requests: write` to post PR conversation comments, and the result workflow reads labels through `issues/<pr-number>/labels`.

The GPU prompt workflow uses `workflow_run`, which fires after PR review completion even when statuses were posted with `GITHUB_TOKEN`. It must be merged into the default branch before it can trigger. Private-fork runs can have empty `workflow_run.pull_requests`; discovery matches the latest combined review status's run URL to the completed run rather than relying on that array or the workflow's checkout SHA. All GPU label/request/result mutations share a per-PR concurrency group with `queue: max` so later events do not replace a waiting result, and result processing rechecks the head around publication and label addition.

If result processing fails after publishing the GPU status (for example, while adding the label), rerun that result workflow. The same authorized comment can reconcile the label for the same SHA and outcome; a different comment cannot replay an already completed result.
