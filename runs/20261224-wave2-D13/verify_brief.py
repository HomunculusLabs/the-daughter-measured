"""Every URL in the brief must be in searches.txt; every number in its body must be in output.txt."""
import os, re, sys
RUN = os.path.dirname(os.path.abspath(__file__))
b = open(sys.argv[1], encoding="utf-8").read()
out = open(os.path.join(RUN, "output.txt"), encoding="utf-8").read()
log = open(os.path.join(RUN, "searches.txt"), encoding="utf-8").read()
urls = re.findall(r"https?://[^\s)>\]]+", b)
miss = [u for u in urls if u.rstrip("/") not in log]
print("URLs in brief:", len(urls), "| missing from searches.txt:", miss)
body = b.split("---", 2)[2].split("## Sources")[0]
body = re.sub(r"\[\d+\]", " ", body)
toks = re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", re.sub(r"\bD\d\d\b|L\dN\d+|L\dH\d|\bn\d+|EIM-?1|2026\d{4}-wave2-D13|poeti-600k|Daughter-600K|-eim1|3r15py", " ", body))
toks = sorted({t.rstrip(",") for t in toks}, key=lambda t: (len(t), t))
def there(t):
    return re.search(r"(?<![\d.])" + re.escape(t) + r"(?![\d]|\.\d)", out) is not None
print("numbers:", len(toks), "| missing from output.txt:", [t for t in toks if not there(t)])
