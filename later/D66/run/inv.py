# structure-only inventory: no values are printed for count fields
import sys, json, importlib.util
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("pages", "runs/20261225-xmas-D58/pages.py")
P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
A = P.read("A"); rows = P.flight_rows(A); comp = P.components(rows)
def shape(x, d=0, key=""):
    pad = "  "*d
    if isinstance(x, dict):
        print(pad + f"{key} dict keys={list(x)[:14]}{'...' if len(x)>14 else ''}")
        if d < 4:
            for k in list(x)[:14]: shape(x[k], d+1, k)
    elif isinstance(x, list):
        print(pad + f"{key} list n={len(x)}")
        if x and d < 5: shape(x[0], d+1, "[0]")
    else:
        t = type(x).__name__
        print(pad + f"{key} {t}" + (f" '{x[:90]}'" if isinstance(x, str) else " <num hidden>"))
for name, data in comp.items():
    if name in ("WeddingTimeline",): print("==", name, "(known)"); continue
    print("==", name); shape(data)
