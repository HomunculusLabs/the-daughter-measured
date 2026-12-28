#!/usr/bin/env bash
# Run in the study directory, not occupying a model CPU slot. Reader tools restricted to file only.
set -eu
umask 077
[[ "$PWD" == 'runs/20261227-burn-D108' ]]
[[ -s manifest.json && -s order.txt ]]
mapfile -t ids <order.txt
[[ ${#ids[@]} = 8 ]]
mkdir dispatch
launch() {
  local id="$1" folder="$PWD/$1" code=0
  [[ "$id" =~ ^r[[:xdigit:]]{10}$ && -s "$folder/BRIEF.md" && -s "$folder/poems.txt" && ! -e "$folder/votes.txt" ]]
  (set -C; date -Is >"dispatch/$id.start")
  agent-cli chat --oneshot --ignore-user-config -t file -m gpt-6.3-astra --provider openai-codex --reasoning high --in "$folder" -q "Read BRIEF.md and carry it out completely." < /dev/null >"dispatch/$id.log" 2>&1 || code=$?
  printf '%s %s\n' "$(date -Is)" "$code" >"dispatch/$id.end"
  printf 'reader %s exit=%s, result file: ' "$id" "$code"
  if [[ -s "$folder/votes.txt" ]]; then
    sha256sum "$folder/votes.txt" >"dispatch/$id.sha256"
    printf 'present\n'
  else
    printf 'missing\n'
  fi
}
for i in 0 2 4 6; do
  x="${ids[i]}"; y="${ids[i+1]}"
  launch "$x" & left=$!
  launch "$y" & right=$!
  wait "$left"; wait "$right"
  if [[ ! -s "$x/votes.txt" && ! -s "$y/votes.txt" ]]; then
    printf 'Both attempts failed; stop to diagnose before spending more sessions.\n'
    exit 2
  fi
done
