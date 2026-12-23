#!/usr/bin/env bash
# Re-download the handbook pages in data/handbook. Not needed to run the app: a copy is included.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
tmp="$(mktemp -d)"
git clone -q --depth 1 --filter=blob:none --sparse https://gitlab.com/gitlab-com/content-sites/handbook.git "$tmp/hb"
git -C "$tmp/hb" sparse-checkout set content/handbook/people-group content/handbook/finance
mkdir -p "$here/data/handbook"
# Skip personal profile pages ("readmes") and near-empty pages.
(cd "$tmp/hb/content/handbook" && find people-group finance -name '*.md' -size +1k ! -path '*/readmes/*' -print0 |
  tar --null -T - -cf -) | tar -xf - -C "$here/data/handbook"
cp "$tmp/hb/LICENSE" "$here/data/HANDBOOK_LICENSE"
git -C "$tmp/hb" rev-parse HEAD > "$here/data/HANDBOOK_COMMIT"
echo "Pages: $(find "$here/data/handbook" -name '*.md' | wc -l). Temporary copy left in $tmp"
