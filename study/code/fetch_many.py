"""Walk the headers of a remote monthly Marconi100 tar with HTTP range requests and download only members whose name contains a key.
usage: fetch_member.py RECORD:MONTH KEY OUTDIR   (header listing is cached in /tmp/work/ls)"""
import sys, os, json, tarfile, time, threading
import requests, re
rec, m = sys.argv[1].split(":"); KEY = sys.argv[2]; OUT = sys.argv[3]; NEED = int(sys.argv[4])
u = f"https://zenodo.org/api/records/{rec}/files/{m}.tar/content"
S = requests.Session()
def rng(a, b, stream=False):
    for k in range(12):
        try:
            r = S.get(u, headers={"Range": f"bytes={a}-{b}"}, timeout=90, stream=stream)
            if r.status_code == 429:
                time.sleep(min(65, int(r.headers.get("retry-after", "20")) + 1)); continue
            assert r.status_code == 206, r.status_code
            left = int(r.headers.get("x-ratelimit-remaining", "99"))
            if left < 12:
                time.sleep(4)
            return r
        except Exception as e:
            print("retry", m, a, repr(e)[:120], flush=True); time.sleep(3 * (k + 1))
    raise SystemExit("range failed")
total = int(rng(0, 511).headers["content-range"].split("/")[1])
ls = f"/tmp/work/ls/{m}.jsonl"
L = [json.loads(x) for x in open(ls)] if os.path.exists(ls) else []
off = L[-1]["next"] if L else 0
o = open(ls, "a")
def fetch(e):
    p = os.path.join(OUT, m, os.path.normpath(e["name"]).lstrip("/"))
    assert ".." not in p.split("/")
    if os.path.exists(p) and os.path.getsize(p) == e["size"]: return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".part", "wb") as f:
        pos = 0
        while pos < e["size"]:
            r = rng(e["data"] + pos, e["data"] + e["size"] - 1, True)
            try:
                for c in r.iter_content(1 << 20):
                    f.write(c); pos += len(c)
            except Exception as x:
                print("cut", pos, repr(x)[:100], flush=True)
    os.rename(p + ".part", p); print("got", p, e["size"], flush=True)
hits = [e for e in L if re.search(KEY, e["name"]) and e["size"]]
buf = b""; bo = 0; W = 1024; long = None; n = len(L)
while True:
    if len(hits) >= NEED: break
    if off + 512 > total: break
    if not (bo <= off and off + 512 <= bo + len(buf)):
        bo = off; buf = rng(off, min(off + W - 1, total - 1)).content
    h = buf[off - bo: off - bo + 512]
    if h == b"\0" * 512: break
    t = tarfile.TarInfo.frombuf(h, "utf-8", "replace")
    if t.type in (b"L", b"x"):
        d = rng(off + 512, off + 511 + t.size).content
        long = d.rstrip(b"\0").decode() if t.type == b"L" else next((l.split(" path=")[1] for l in d.decode(errors="replace").split("\n") if " path=" in l), None)
        off += 512 + (t.size + 511) // 512 * 512; continue
    size = t.size if t.isfile() else 0
    e = dict(name=long or t.name, size=size, data=off + 512, next=off + 512 + (size + 511) // 512 * 512); long = None
    L.append(e); o.write(json.dumps(e) + "\n"); o.flush(); n += 1
    if re.search(KEY, e["name"]) and size: hits.append(e)
    W = 1 << 18 if size < 100000 else 1024
    off = e["next"]
print(m, "headers", n, "hits", len(hits), "at", round(off / 1e9, 2), "of", round(total / 1e9, 2), "GB", flush=True)
for e in hits: fetch(e)
