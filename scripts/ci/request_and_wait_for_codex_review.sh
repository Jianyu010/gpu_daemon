#!/usr/bin/env bash
set -euo pipefail

: "${GH_TOKEN:?GH_TOKEN is required}"
: "${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}"
: "${PR_NUMBER:?PR_NUMBER is required}"
: "${HEAD_SHA:?HEAD_SHA is required}"
: "${GITHUB_RUN_URL:?GITHUB_RUN_URL is required}"

CODEX_REVIEW_BOT="${CODEX_REVIEW_BOT:-chatgpt-codex-connector[bot]}"
STATUS_CONTEXT="TAPID Architecture + Codex"
HELPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tapid-codex-review.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

post_status() {
  local state="$1" description="$2"
  gh api --method POST "repos/$GITHUB_REPOSITORY/statuses/$HEAD_SHA" \
    -f state="$state" \
    -f context="$STATUS_CONTEXT" \
    -f description="${description:0:140}" \
    -f target_url="$GITHUB_RUN_URL" >/dev/null
}

post_comment() {
  local body="$1"
  gh api --method POST "repos/$GITHUB_REPOSITORY/issues/$PR_NUMBER/comments" \
    -f body="$body" >/dev/null
}

mark_classified() {
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    printf 'classified=true\n' >>"$GITHUB_OUTPUT"
  fi
}

# Subscription-backed Codex rejects requests from github-actions[bot]. Observe
# integration-triggered reviews and explain the setup/manual fallback instead.
printf -v request_body '<!-- tapid-codex-review-wait:%s -->\nArchitecture checks passed. Waiting for an automatic Codex review of commit `%s`. Enable automatic review for all PRs and new commits in the connected repository settings. If no review starts (including older/reopened PRs), a maintainer with a connected Codex account must request a review; see `docs/CI.md`. The Actions bot cannot request subscription-backed reviews. This gate stays closed until an exact-head review completes.' "$HEAD_SHA" "$HEAD_SHA"
gh api --method POST "repos/$GITHUB_REPOSITORY/issues/$PR_NUMBER/comments" \
  -f body="$request_body" >"$TMP_DIR/request.json"
request_id=$(jq -r .id "$TMP_DIR/request.json")

timeout_seconds="${CODEX_REVIEW_TIMEOUT_SECONDS:-1800}"
poll_seconds="${CODEX_REVIEW_POLL_SECONDS:-20}"
deadline=$((SECONDS + timeout_seconds))
while (( SECONDS < deadline )); do
  gh api --paginate "repos/$GITHUB_REPOSITORY/pulls/$PR_NUMBER/reviews?per_page=100" \
    --jq '.[]' | jq -s '.' >"$TMP_DIR/reviews.json"
  review_id=$(jq -r --arg sha "$HEAD_SHA" --arg bot "$CODEX_REVIEW_BOT" \
    '[.[] | select(.commit_id == $sha and .user.login == $bot and .state != "PENDING" and .state != "DISMISSED")] | sort_by(.submitted_at) | last | .id // empty' \
    "$TMP_DIR/reviews.json")

  if [[ -n "$review_id" ]]; then
    gh api --paginate "repos/$GITHUB_REPOSITORY/pulls/$PR_NUMBER/reviews/$review_id/comments?per_page=100" \
      --jq '.[]' | jq -s '.' >"$TMP_DIR/review-comments.json"
    jq -n --arg id "$review_id" --slurpfile comments "$TMP_DIR/review-comments.json" \
      '{($id): $comments[0]}' >"$TMP_DIR/comments.json"
  else
    printf '{}\n' >"$TMP_DIR/comments.json"
  fi
  gh api --paginate "repos/$GITHUB_REPOSITORY/issues/$PR_NUMBER/comments?per_page=100" \
    --jq '.[]' | jq -s '.' >"$TMP_DIR/issue-comments.json"
  gh api --paginate "repos/$GITHUB_REPOSITORY/issues/$PR_NUMBER/reactions?per_page=100" \
    --jq '.[]' | jq -s '.' >"$TMP_DIR/reactions.json"
  gh api --paginate "repos/$GITHUB_REPOSITORY/issues/comments/$request_id/reactions?per_page=100" \
    --jq '.[]' | jq -s '.' >"$TMP_DIR/request-reactions.json"
  # A clean manually requested review can react on the maintainer's command,
  # not the PR or this workflow's waiting comment. Include those reactions;
  # the helper still requires the configured bot, completion time, and SHA.
  jq -r '[.[] | select(.user.type == "User" and ((.body // "") | test("^@codex review([[:space:]]|$)")))] | sort_by(.created_at, .id) | last | .id // empty' \
    "$TMP_DIR/issue-comments.json" >"$TMP_DIR/manual-request-ids.txt"
  : >"$TMP_DIR/manual-reactions.jsonl"
  while IFS= read -r manual_id; do
    [[ "$manual_id" =~ ^[0-9]+$ ]] || continue
    gh api --paginate "repos/$GITHUB_REPOSITORY/issues/comments/$manual_id/reactions?per_page=100" \
      --jq '.[]' >>"$TMP_DIR/manual-reactions.jsonl"
  done <"$TMP_DIR/manual-request-ids.txt"
  jq -s '.' "$TMP_DIR/manual-reactions.jsonl" >"$TMP_DIR/manual-reactions.json"
  jq -s 'add' "$TMP_DIR/reactions.json" "$TMP_DIR/request-reactions.json" \
    "$TMP_DIR/manual-reactions.json" >"$TMP_DIR/all-reactions.json"
  set +e
  python3 "$HELPER_DIR/codex_review_gate.py" \
    --head-sha "$HEAD_SHA" \
    --reviewer "$CODEX_REVIEW_BOT" \
    --reviews "$TMP_DIR/reviews.json" \
    --comments "$TMP_DIR/comments.json" \
    --issue-comments "$TMP_DIR/issue-comments.json" \
    --reactions "$TMP_DIR/all-reactions.json" >"$TMP_DIR/result.json"
  rc=$?
  set -e
  state=$(jq -r '.state' "$TMP_DIR/result.json")
  if [[ "$state" != pending ]]; then
    cat "$TMP_DIR/result.json"
  fi
  case "$state" in
    passed)
      if [[ -z "$review_id" ]]; then
        # The integration's summary abbreviates the SHA. Resolve it through
        # GitHub before accepting the clean-reaction fallback.
        resolved_sha=$(gh api "repos/$GITHUB_REPOSITORY/commits/${HEAD_SHA:0:7}" --jq '.sha')
        if [[ "$resolved_sha" != "$HEAD_SHA" ]]; then
          post_status failure "Codex summary does not resolve to this exact commit"
          exit 1
        fi
      fi
      post_status success "Codex review has no P0/P1 or unclassified findings"
      printf -v body '<!-- tapid-codex-review-result:%s -->\nCodex code review completed for this commit with no P0/P1 findings. When all PR review checks finish successfully, CI will post the local GPU smoke prompt automatically. A passing maintainer `TAPID_GPU_RESULT` adds `ready`.' "$HEAD_SHA"
      post_comment "$body"
      mark_classified
      exit 0
      ;;
    blocked)
      post_status failure "Codex review found P0/P1 issues"
      printf -v body '<!-- tapid-codex-review-result:%s -->\nCodex found P0/P1 issues in this commit. Please address the inline review findings and push an update; the review gate will run again.' "$HEAD_SHA"
      post_comment "$body"
      mark_classified
      exit 1
      ;;
    unclassified)
      post_status failure "Codex review contains findings without severity labels"
      printf -v body '<!-- tapid-codex-review-result:%s -->\nCodex posted an inline finding without a recognized P0-P3 severity. This gate is held for maintainer review so unclassified findings are not silently treated as clear.' "$HEAD_SHA"
      post_comment "$body"
      mark_classified
      exit 1
      ;;
    pending)
      ;;
    *)
      cat "$TMP_DIR/result.json" >&2
      post_status failure "Could not classify Codex review"
      exit "$rc"
      ;;
  esac
  sleep "$poll_seconds"
done

post_status failure "Codex did not complete a review for this commit before timeout"
printf -v body '<!-- tapid-codex-review-timeout:%s -->\nNo completed Codex review was received for this commit before timeout. Enable automatic reviews in the connected repository settings, or request a review from a Codex-connected maintainer account, then rerun this workflow. See `docs/CI.md`; the Actions bot cannot start subscription-backed reviews.' "$HEAD_SHA"
post_comment "$body"
exit 1
