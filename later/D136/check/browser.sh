#!/bin/sh
# Launched by D136's reviewed isolate.Browser transport, in its bwrap only.
set -eu
ulimit -c 0
saw_lo=no
while IFS=: read -r dev rest; do
    case "$dev" in
        *'|'*) continue ;;
        *lo) saw_lo=yes ;;
        *) exit 21 ;;
    esac
done < /proc/net/dev
[ "$saw_lo" = yes ]
while read -r iface rest; do [ "$iface" = Iface ] || exit 22; done < /proc/net/route
printf 'sandbox net=%s devices=lo routes=0\n' "$(readlink /proc/self/ns/net)" >&2
exec 3<&0 4>&1 </dev/null 1>&2
exec /usr/lib/chromium/chromium --headless --remote-debugging-pipe --no-startup-window \
  --no-first-run --disable-extensions --user-data-dir=/work/check --incognito \
  --disable-background-networking --disable-sync --disable-component-update \
  --disable-default-apps --disable-breakpad --no-default-browser-check --disable-gpu \
  --disable-software-rasterizer --disable-dev-shm-usage --js-flags=--single-threaded
