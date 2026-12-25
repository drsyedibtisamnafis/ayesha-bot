"""Make one test Reel WITHOUT posting it (used by the "Run workflow -> test" button).
The video and a short log are saved in the repo folder preview/ so they can be checked."""
import json
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

import yaml

import backgrounds
import reel_maker
import store
import talks

BASE = Path(__file__).resolve().parent
os.chdir(BASE)
t0 = time.time()
cfg = yaml.safe_load(open("config.yaml"))
lib = ((cfg.get("source") or {}).get("quotes") or {}).get("library") or "quotes_library.json"
q = random.choice(json.load(open(lib, encoding="utf-8")))
print(f"quote: {q['q']} — {q['a']}")
tmp_db = store.PostedStore(os.path.join(tempfile.mkdtemp(), "test.json"))   # real history is untouched
bg, credit, key, desc = backgrounds.get_background(cfg, tmp_db, q.get("bg"))
talk = None
if cfg.get("reel", {}).get("talk", True):
    talk = {"explain": q["e"], "question": q["k"]} if q.get("e") and q.get("k") else talks.get_talk(q["q"], q["a"])
if talk:
    print(f"question: {talk['question']}")
out, dur = reel_maker.make_reel(q["q"], q["a"], bg, "downloads/test_reel.mp4", cfg.get("reel", {}), talk=talk,
                                author_spoken=q.get("say_author"))
Path("preview").mkdir(exist_ok=True)
shutil.copy(out, "preview/test_reel.mp4")
print(f"TEST OK: {dur:.1f}s Reel made in {(time.time() - t0) / 60:.1f} min (not posted)")
