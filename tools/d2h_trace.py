import json

ev = json.load(open("/tmp/trace.json"))["traceEvents"]
ops = [e for e in ev if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "python_function", "user_annotation")]
mem = [e for e in ev if "DtoH" in str(e.get("name", ""))]

for m in mem:
    t = m["ts"]
    inside = [e for e in ops if e["ts"] <= t <= e["ts"] + e.get("dur", 0)]
    inside.sort(key=lambda e: e.get("dur", 0))
    print(m["name"])
    for e in inside[:3]:
        print("   <-", e["name"], "dur=%.1fus" % e.get("dur", 0))
        