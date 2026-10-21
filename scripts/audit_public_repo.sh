#!/usr/bin/env bash
# Checks to run before every push: no private paths, internal notes, credentials or large
# binaries in the tracked files.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
fail=0
files=$(git ls-files 2>/dev/null || find . -type f -not -path './.git/*')

pat='/data/niran|/home/|/tmp/claude|rout/geo|rwork/|rdata_ext|geo/honestseg|exports/honestseg|honestseg_tmi|hot\.md|PLAN_v2|IMPLEMENTATION_LOG|[Cc]laude|[Ff]able|[Cc]odex|[Aa]nthropic|[Oo]pus [0-9]|Co-Authored-By|[Aa]stra\b|IITH host|kitsune'
hits=$(echo "$files" | grep -v -E '^(registration/|scripts/audit_public_repo.sh$)' | xargs grep -I -n -E "$pat" 2>/dev/null)
if [ -n "$hits" ]; then echo "internal references:"; echo "$hits" | head -40; fail=1; fi

secrets='(api[_-]?key|secret[_-]?key|password|passwd|access[_-]?token|auth[_-]?token)["'"'"']?[[:space:]]*[=:][[:space:]]*["'"'"']?[A-Za-z0-9_/+=-]{16,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----'
s=$(echo "$files" | xargs grep -I -n -E -i "$secrets" 2>/dev/null)
if [ -n "$s" ]; then echo "credential-like text:"; echo "$s" | head; fail=1; fi

big=$(echo "$files" | while read -r f; do [ -f "$f" ] && [ "$(stat -c %s "$f")" -gt 5000000 ] && echo "$f"; done)
if [ -n "$big" ]; then echo "files over 5 MB:"; echo "$big"; fail=1; fi

bin=$(echo "$files" | grep -E '\.(pth|pt|ckpt|tar|safetensors|zip|nii|nii\.gz|dcm|jpe?g)$')
if [ -n "$bin" ]; then echo "model or image files:"; echo "$bin"; fail=1; fi

if git rev-parse --git-dir >/dev/null 2>&1; then
  if git log --format='%an <%ae>%n%B' | grep -i -E 'co-authored-by|claude|anthropic' >/dev/null; then
    echo "commit messages mention a co-author or an assistant"; fail=1
  fi
fi
[ $fail = 0 ] && echo "audit passed" || echo "audit FAILED"
exit $fail
