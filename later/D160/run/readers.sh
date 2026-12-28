#!/usr/bin/env bash
# Four isolated sessions per phase, two at once. No grade or guess file is reused.
set -euo pipefail
umask 077
[[ "$PWD" == runs/20261227-burn-D160 && -s draw.json ]]
role=${1:?grade or guess}
if [[ $role == grade ]]; then
  [[ ! -e grade.lock && ! -e guess.order ]]; mkdir logs
elif [[ $role == guess ]]; then
  [[ -s grade.lock && ! -e guess.lock ]]; mkdir logs/guess
else exit 1; fi
mapfile -t order <"$role.order"
[[ ${#order[@]} = 4 ]]
launch() {
  local id="$1" folder="$PWD/$1" rc=0 path
  [[ $id =~ ^b[[:xdigit:]]{14}$ && -s $folder/BRIEF.md && -s $folder/book1.txt && -s $folder/book2.txt && ! -e $folder/answers1.txt && ! -e $folder/answers2.txt ]]
  ( set -C; date -Ins >"logs/$id.start" )
  agent-cli chat --oneshot --ignore-user-config -t file -m gpt-6.3-astra --provider openai-codex --reasoning high --in "$folder" -q "Read BRIEF.md and carry it out completely." < /dev/null >"logs/$id.log" 2>&1 || rc=$?
  for path in "$id/answers1.txt" "$id/answers2.txt"; do
    if [[ -s $path && ! -L $path ]]; then sha256sum "$path" >>"logs/$id.sha"; fi
  done
  printf '%s %s\n' "$(date -Ins)" "$rc" >"logs/$id.end"
  printf '%s %s %s rc=%s files=%s/%s\n' "$(date -Is)" "$role" "$id" "$rc" "$([[ -s $id/answers1.txt ]] && printf yes || printf no)" "$([[ -s $id/answers2.txt ]] && printf yes || printf no)"
}
for i in 0 2; do
  launch "${order[i]}" & a=$!
  launch "${order[i+1]}" & b=$!
  wait "$a"; wait "$b"
  if [[ ! -s logs/${order[i]}.sha && ! -s logs/${order[i+1]}.sha ]]; then printf 'Both missing: diagnose route first\n'; exit 2; fi
done
