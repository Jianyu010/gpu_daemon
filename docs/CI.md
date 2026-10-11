# TAPID pull request CI

TAPID pull requests use three merge gates:

1. **Architecture checks** run for every opened, updated, reopened, or ready-for-review PR. The workflow checks out the base branch's trusted source-contract scripts and runs them against the PR source snapshot. It publishes the `TAPID Architecture + Codex` commit status.
2. **Codex code review** is evaluated after architecture checks pass. By default the workflow waits for the connected integration to review that exact head commit and evaluates its summary and inline findings. Automatic integration reviews may start alongside the architecture job; the combined gate requires both to pass. With the optional connected-account trigger below, a review can instead be requested strictly after architecture checks. P0/P1 findings and findings without a `[P0]`–`[P3]` severity fail this gate; P2/P3 findings are allowed and remain visible on the PR. The same `TAPID Architecture + Codex` status passes only after both stages pass.
3. **Local Codex GPU smoke** is requested when a maintainer or repository admin applies the `ready` label. Preflight verifies the label actor and the passing combined status for the current head SHA, then posts a ready-to-paste prompt for the maintainer's local Codex session. Codex uses the `hp-laptop` skill to reach `gpu_node` and runs the Phase 3, Phase 4, and IPC E2E suite through `gpu run`.
4. **Manual result reporting** happens when the maintainer posts `TAPID_GPU_RESULT pass <sha>`, `TAPID_GPU_RESULT fail <sha>`, or `TAPID_GPU_RESULT error <sha>` on the PR. A second workflow accepts the report only from a maintainer/admin, for the exact current head SHA, while the `ready` label and pending GPU request remain present. It publishes the `TAPID GPU smoke` commit status, which can be required by branch protection.

## Repository setup

Connect this repository in [Codex Code Review settings](https://chatgpt.com/codex/cloud/settings/code-review). Enable automatic review for **all PRs**, including developer PRs, and choose the review trigger that includes new commits. These settings live outside GitHub Actions; workflow files cannot enable them. No OpenAI API key is needed. The workflow needs the reviewer's GitHub login; set repository variable `TAPID_CODEX_REVIEWER` if it differs from `chatgpt-codex-connector[bot]`.

Codex rejects `@codex review` comments from `github-actions[bot]` with an account-connection message. The default workflow therefore observes integration reviews and posts a waiting/setup message instead of an ineffective bot request. Existing/reopened PRs may need a maintainer with a connected Codex account to comment exactly `@codex review`; rerun the workflow if its wait already timed out.

For strictly sequential automatic requests, optionally configure repository secret `TAPID_CODEX_TRIGGER_TOKEN`: a repository-scoped fine-grained GitHub token from an account already connected to Codex, with permission to write PR conversation comments. Then disable automatic integration reviews. The token is used only for the review-request POST in the trusted job, never for fork checkout or publishing statuses. Do not reuse a broad local CLI token. Without this secret, the default integration-observation mode applies.

Add a repository label named `ready`. Configure branch protection or a ruleset to require both `TAPID Architecture + Codex` and `TAPID GPU smoke`; this makes the maintainer's local GPU result a merge gate. GitHub branch protection is repository configuration and cannot be enabled by these workflow files alone.

GitHub evaluates `pull_request_target` workflow definitions from the base branch. These gates become active for other PRs only after the workflow files have landed on the repository's base branch.

Fork source inspection runs in a separate job with only `contents: read`. Checkout explicitly opts into static fork inspection and fetches the base repository's `refs/pull/<number>/head` reference, so private forks need no additional access token. The job verifies that the fetched SHA matches the triggering event. It persists no credentials and executes only the base branch's trusted contracts; the copied contract directory is replaced completely so a PR cannot inject extra executable checks. Status updates and Codex requests run in separate jobs with write permissions and no fork checkout.

Codex may complete a clean review without submitting a PR review object. In that case the gate accepts only the configured bot's completed Code Review summary for this head plus its thumbs-up reaction at or after completion; GitHub must resolve the abbreviated summary commit to the exact head SHA. A running summary, stale reaction, security-only summary, or another user's reaction cannot pass the gate. Submitted reviews still take precedence and their P0/P1 or unclassified findings block it.

GitHub's Codex integration cannot start a job inside your local Codex session, so this flow deliberately hands the final stage to you: copy the prompt from the PR comment into local Codex, let it use `gpu_node`, review its evidence, then post the exact result command. No self-hosted GitHub runner or OpenAI API key is needed for this local GPU stage. The `ready` trigger itself is automatic, but Codex execution remains a local, maintainer-controlled action.

The prompt asks Codex to verify the exact PR SHA, use four GPUs with `ARCH=sm_89`, and run every CUDA command through the existing `gpu run` reservation wrapper. It forbids code edits, commits, and pushes. Only report `pass` if all requested commands ran successfully; use `fail` for a test failure and `error` for infrastructure or reservation problems.

## Local verification

Run the pure gate and workflow contract tests with:

```sh
python3 -m pytest -q -p no:cacheprovider \
  tests/ut/python/test_architecture_lint_isolation.py \
  tests/ut/python/test_codex_review_gate.py \
  tests/ut/python/test_gpu_ready_gate.py \
  tests/ut/python/test_tapid_ci_workflow_contract.py
```

The architecture workflow invokes `scripts/ci/run_architecture_lints.sh` with a checked-out PR directory. It copies source files into a temporary directory and replaces the PR's source-contract scripts with the base branch versions before running them.

Trusted CI helpers are checked out at `github.workflow_sha`, the exact trusted revision hosting the running workflow. PR event payloads can retain an older `base.sha` after a base-branch merge; using that field can silently run obsolete gate scripts.
