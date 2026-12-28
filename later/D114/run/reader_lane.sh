#!/usr/bin/env bash
# bash reader_lane.sh 1 and bash reader_lane.sh 2 together: one child per lane at a time.
set -eu
case "$1" in 1) readers='1 3 5 7';; 2) readers='2 4 6 8';; *) exit 2;; esac
[[ -f deck.sha256 ]]
for i in $readers; do
  folder="$PWD/reader$i"
  [[ -d $folder && ! -e dispatch$i.log && ! -e $folder/P.marks && ! -e $folder/S.marks ]]
  echo "reader$i begin $(date -Ins)"
  result=0
  agent-cli chat --oneshot --ignore-user-config -t file -m gpt-6.3-astra --provider openai-codex --reasoning high --in "$folder" -q "Read BRIEF.md and carry it out completely." < /dev/null > "dispatch$i.log" 2>&1 || result=$?
  echo "reader$i returned $result $(date -Ins)"
  if [[ ! -s $folder/P.marks && ! -s $folder/S.marks ]]; then
    echo 'No marks from this session. Pausing this lane.'; exit 3
  fi
  for form in P S; do
    if [[ -s $folder/$form.marks ]]; then
      sha256sum "reader$i/$form.marks" >> "sealed$i.sha256"
    fi
  done
done
