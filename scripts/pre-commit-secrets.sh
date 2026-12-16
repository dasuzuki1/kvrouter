#!/usr/bin/env bash
# Zero-dependency secret and personal-path scanner for git pre-commit and CI.
#
# Usage:
#   scripts/pre-commit-secrets.sh        # Scan staged diff (git diff --cached)
#   scripts/pre-commit-secrets.sh --all  # Scan all tracked files (git ls-files)
set -euo pipefail

MODE="staged"
if [ "${1:-}" = "--all" ]; then
  MODE="all"
elif [ -n "${1:-}" ]; then
  echo "Usage: $0 [--all]" >&2
  exit 2
fi

# Combined ERE pattern matching private keys, common API tokens, and personal local paths.
# Written so the regex literals themselves do not self-match.
PATTERN='-----BEGIN ([A-Z0-9 ]+ )?PRIVATE KEY-----|sk-(proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,}|hf_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|(/Users/|/home/)[A-Za-z0-9._-]+'

found=0

if [ "$MODE" = "all" ]; then
  while IFS= read -r -d '' file; do
    if [ ! -f "$file" ]; then
      continue
    fi
    rc=0
    matches="$(grep -nIE -e "$PATTERN" -- "$file")" || rc=$?
    if [ "$rc" -eq 0 ]; then
      while IFS= read -r line; do
        printf 'SECRET/PATH MATCH: %s:%s\n' "$file" "$line" >&2
      done <<< "$matches"
      found=1
    elif [ "$rc" -gt 1 ]; then
      echo "ERROR: grep failed on $file (exit $rc)" >&2
      exit "$rc"
    fi
  done < <(git ls-files -z)
else
  current_file=""
  while IFS= read -r line; do
    case "$line" in
      "+++ b/"*)
        current_file="${line#+++ b/}"
        ;;
      "+++ /dev/null")
        current_file=""
        ;;
      "+"*)
        # Skip diff file headers (already handled above) and check added content.
        added="${line#+}"
        rc=0
        printf '%s\n' "$added" | grep -qE -e "$PATTERN" || rc=$?
        if [ "$rc" -eq 0 ]; then
          printf 'SECRET/PATH MATCH (staged): %s: %s\n' "$current_file" "$added" >&2
          found=1
        elif [ "$rc" -gt 1 ]; then
          echo "ERROR: grep failed on staged diff for $current_file (exit $rc)" >&2
          exit "$rc"
        fi
        ;;
    esac
  done < <(git diff --cached --no-color --unified=0 --diff-filter=ACMR -- .)
fi

if [ "$found" -ne 0 ]; then
  echo "ERROR: Potential secret or personal local path detected. Commit aborted." >&2
  exit 1
fi

if [ "$MODE" = "all" ]; then
  echo "OK: 0 secrets or personal paths found across tracked files."
fi
exit 0
