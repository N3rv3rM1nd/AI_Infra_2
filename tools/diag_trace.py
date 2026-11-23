import collections
import json

ev = json.load(open("/tmp/trace.json"))["traceEvents"]
print("总事件:", len(ev))
print("ph分布:", collections.Counter(e.get("ph") for e in ev).most_common(8))
print("cat分布:", collections.Counter(e.get("cat") for e in ev).most_common(12))

mem = [e for e in ev if "DtoH" in str(e.get("name", ""))]
print("\nDtoH事件:")
for m in mem:
    print(" ", m["name"], "ph=", m.get("ph"), "cat=", m.get("cat"),
          "tid=", m.get("tid"), "ts=", m.get("ts"), "dur=", m.get("dur"),
          "args=", m.get("args"))

for m in mem:
    t = m["ts"]
    near = [e for e in ev if e.get("ph") == "X" and e["ts"] <= t <= e["ts"] + e.get("dur", 0)]
    near.sort(key=lambda e: e.get("dur", 0))
    print("\n包住", m["name"], "的事件数:", len(near))
    for e in near[:5]:
        print("   <-", e.get("cat"), e.get("name"), "tid=", e.get("tid"),
              "dur=%.1f" % e.get("dur", 0))
