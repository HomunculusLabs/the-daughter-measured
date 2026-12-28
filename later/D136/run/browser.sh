#!/bin/sh
# Invoked only inside bubblewrap. No host home, devices, sockets or writable binds.
set -eu
ulimit -c 0
printf 'sandbox net=%s devices=' "$(readlink /proc/self/ns/net)" >&2
while IFS=: read -r device rest; do
  case "$device" in
    *'|'*) continue;;
    *lo) printf 'lo' >&2;;
    *) printf 'unexpected device\n' >&2; exit 91;;
  esac
done < /proc/net/dev
printf ' routes=' >&2
count=0
while read -r name rest; do
  if [ "$name" != Iface ]; then count=$((count+1)); fi
done < /proc/net/route
printf '%s\n' "$count" >&2
test "$count" -eq 0
# CDP uses child fds 3 and 4, not a port. Stderr is separate from this pipe.
exec 3<&0 4>&1 </dev/null 1>&2
exec /usr/lib/chromium/chromium --headless --remote-debugging-pipe \
  --user-data-dir=/work/fresh --incognito --no-default-browser-check --no-first-run \
  --disable-background-networking --disable-breakpad --disable-sync --disable-extensions \
  --disable-gpu --disable-software-rasterizer --disable-dev-shm-usage \
  --disable-component-update --disable-default-apps --no-startup-window \
  --js-flags=--single-threaded
