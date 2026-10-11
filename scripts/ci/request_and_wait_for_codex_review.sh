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

review_request="<!-- tapid-codex-review-request:${HEAD_SHA}:${GITHUB_RUN_ID:-manual} -->"
printf -v request_body '@codex review\n\n%s' "$review_request"
gh api --method POST "repos/$GITHUB_REPOSITORY/issues/$PR_NUMBER/comments" \
  -f body="$request_body" >/dev/null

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
    set +e
    python3 "$HELPER_DIR/codex_review_gate.py" \
      --head-sha "$HEAD_SHA" \
      --reviewer "$CODEX_REVIEW_BOT" \
      --reviews "$TMP_DIR/reviews.json" \
      --comments "$TMP_DIR/comments.json" >"$TMP_DIR/result.json"
    rc=$?
    set -e
    state=$(jq -r '.state' "$TMP_DIR/result.json")
    case "$state" in
      passed)
        post_status success "Codex review has no P0/P1 or unclassified findings"
        printf -v body '<!-- tapid-codex-review-result:%s -->\nCodex code review completed for this commit with no P0/P1 findings. Please message @Jianyu010 to request the maintainer GPU smoke run; the maintainer will add the `ready` label.' "$HEAD_SHA"
        post_comment "$body"
        exit 0
        ;;
      blocked)
        post_status failure "Codex review found P0/P1 issues"
        printf -v body '<!-- tapid-codex-review-result:%s -->\nCodex found P0/P1 issues in this commit. Please address the inline review findings and push an update; the review gate will run again.' "$HEAD_SHA"
        post_comment "$body"
        exit 1
        ;;
      unclassified)
        post_status failure "Codex review contains findings without severity labels"
        printf -v body '<!-- tapid-codex-review-result:%s -->\nCodex posted an inline finding without a recognized P0-P3 severity. This gate is held for maintainer review so unclassified findings are not silently treated as clear.' "$HEAD_SHA"
        post_comment "$body"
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
  fi
  sleep "$poll_seconds"
done

post_status failure "Codex did not submit a review for this commit before timeout"
printf -v body '<!-- tapid-codex-review-timeout:%s -->\nThe Codex review was not received for this commit before the wait timed out. Please confirm the repository is connected to Codex Code Review and rerun the TAPID PR Review workflow.' "$HEAD_SHA"
post_comment "$body"
exit 1
