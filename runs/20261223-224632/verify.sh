#!/usr/bin/env bash
# Step 8: verify-then-check-off — every number quoted in brief D01 must be
# greppable in this run's output.txt. Metadata (dates, run ids, D01) excluded.
cd "$(dirname "$0")" || exit 1
OUT=output.txt
fail=0
for tok in \
  "0.113" "n=117" "0.101" "n=116" "0.261" "0.179" "0.193" "0.229" \
  "pos 2..15" "0.283" "pos 14" "2.49" "pos 16+" "0.378" "n=683" \
  "0.289" "n=93" "0.259" "n=1827" "0.205" "0.228" "0.235" "0.196" "0.204" \
  "600" "93" "3.9/poem" "92" "13.3" "median 10" "max 65" "24" "0.35" \
  "seeds 1-3" "1920" "temp 0.85" "seeds 1..24" "1-2" "3-4" "5-7" "8-12" "13+"
do
  if grep -qF -- "$tok" "$OUT"; then
    echo "PASS  $tok"
  else
    echo "FAIL  $tok"
    fail=1
  fi
done
# arithmetic claims made in the brief (checked, not assumed):
python3 - <<'PY'
ok = True
claims = [
    ("pos0/pos1 both below half of 0.261", 0.113 * 2 < 0.261 and 0.101 * 2 < 0.261),
    ("pos0 and pos1 below corpus mean 0.261", 0.113 < 0.261 and 0.101 < 0.261),
    ("dte spread (0.196..0.235) smaller than collapse gap (0.261-0.113)",
     (0.235 - 0.196) < (0.261 - 0.113)),
]
for name, val in claims:
    print(("PASS  " if val else "FAIL  ") + name)
    ok = ok and val
raise SystemExit(0 if ok else 1)
PY
[ $? -ne 0 ] && fail=1
echo "----"
[ "$fail" -eq 0 ] && echo "VERIFY: all numbers greppable, all claims hold" \
                   || echo "VERIFY: FAILURES ABOVE — do not tick the queue"
exit "$fail"
