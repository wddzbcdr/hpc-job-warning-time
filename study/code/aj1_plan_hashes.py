"""Do the plans still have the text that they had when they were written? The working log holds a hash (or its first digits) for most plans.
Notes on deviations were added later under the last heading of a few plans; the part above that heading must still match.
usage: aj1_plan_hashes.py [OUT.csv]"""
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
log = (ROOT / "RESEARCH_LOG.md").read_text(encoding="utf-8")
known = set(re.findall(r"\b[0-9a-f]{8,64}\b", log))
sha = lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()
logged = lambda h: any(h.startswith(k) for k in known if re.search(r"[a-f]", k) and re.search(r"\d", k))
rows = []
for f in sorted(ROOT.glob("PROTOCOL_v1*.md")):
    text = f.read_text(encoding="utf-8")
    first = text.split("## 偏离记录")[0].rstrip("\n") + "\n\n## 偏离记录\n（暂无）\n"
    plain = text.split("## 后来加的注")[0].rstrip("\n") + "\n"                     # a plan that had no such heading at first
    noted = "## 偏离记录" in text and logged(sha(first)) or "## 后来加的注" in text and logged(sha(plain))
    state = "hash in the log" if logged(sha(text)) else "hash in the log, dated notes added later" if noted else "date only"
    rows.append(dict(plan=f.stem, state=state))
d = pd.DataFrame(rows)
print(d.to_string(index=False)); print(d.state.value_counts().to_string(), "| plans", len(d))
if len(sys.argv) > 1:
    d.to_csv(sys.argv[1], index=False)
