#!/usr/bin/env bash
# File-only one-shots. No model CPU slot occupied during a reader session.
set -euo pipefail
umask 077
[[ "$PWD" == runs/20261227-burn-D117 ]]
[[ -s draw.json ]]
phase=${1:?grade or guess}
if [[ $phase == grade ]]; then
  [[ ! -e locked.json ]]; need=6
  mkdir logs
elif [[ $phase == guess ]]; then
  [[ -s locked.json ]]; need=2
  mkdir logs/classification
else exit 1; fi
mapfile -t ids <"$phase.order"
[[ ${#ids[@]} = "$need" ]]
release() {
  local id="$1" event
  event=$(inotifywait -q -t 1100 -e close_write -e moved_to --include '/(marks\.txt|end-of-session)$' --format '%f' "$PWD/$id")
  [[ $event == marks.txt && -s $id/marks.txt && ! -L $id/marks.txt ]] || return 1
  sha256sum "$id/marks.txt" >"logs/$id.a.sha"
  date -Ins >"logs/$id.seal"
  cp "waiting/$id.md" "logs/$id.release"
  mv "logs/$id.release" "$id/NEXT.md"
}
launch() {
  local id="$1" folder="$PWD/$1" code=0 watcher=0
  [[ $id =~ ^r[[:xdigit:]]{12}$ && -s "$folder/BRIEF.md" && -s "$folder/poems.txt" && ! -e "$folder/marks.txt" && ! -e "$folder/NEXT.md" && ! -e "$folder/guesses.txt" ]]
  ( set -C; date -Ins >"logs/$id.start" )
  if [[ $phase == grade ]]; then release "$id" & watcher=$!; fi
  agent-cli chat --oneshot --ignore-user-config -t file -m gpt-6.3-astra --provider openai-codex --reasoning high --in "$folder" -q "Read BRIEF.md and carry it out completely." < /dev/null >"logs/$id.log" 2>&1 || code=$?
  printf '%s %d\n' "$(date -Ins)" "$code" >"logs/$id.end"
  if [[ $phase == grade ]]; then
    # If an attempt failed before marks.txt, wake its single-use close watcher.
    if [[ ! -e $id/marks.txt ]]; then touch "$id/end-of-session"; fi
    wait "$watcher" || printf 'Primary gate failed: %s\n' "$id"
    if [[ -s $id/extra.txt ]]; then sha256sum "$id/extra.txt" >"logs/$id.b.sha"; fi
    printf '%s %s grade rc=%d primary_lock=%s supplement_lock=%s\n' "$(date -Is)" "$id" "$code" "$([[ -s logs/$id.a.sha ]] && printf yes || printf no)" "$([[ -s logs/$id.b.sha ]] && printf yes || printf no)"
  else
    if [[ -s $id/guesses.txt ]]; then sha256sum "$id/guesses.txt" >"logs/$id.g.sha"; fi
    printf '%s %s classifier rc=%d lock=%s\n' "$(date -Is)" "$id" "$code" "$([[ -s logs/$id.g.sha ]] && printf yes || printf no)"
  fi
}
for ((i=0; i<need; i+=2)); do
  left=${ids[i]}; right=${ids[i+1]}
  launch "$left" & a=$!
  launch "$right" & b=$!
  wait "$a"; wait "$b"
  if [[ $phase == grade && ! -s $left/marks.txt && ! -s $right/marks.txt ]]; then printf 'No grades for this pair. Diagnose before continuing.\n'; exit 2; fi
done
