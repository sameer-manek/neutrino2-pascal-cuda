"""Checks on a running server: recall over a long prompt, and parallel requests."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
import json, urllib.request, concurrent.futures as cf, random
def ask(p, n=800):
    r = urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions", json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":n,"temperature":0}).encode(), {"Content-Type":"application/json"})
    d = json.load(urllib.request.urlopen(r, timeout=900)); return d["choices"][0]["message"].get("content") or "", d["timings"]
# a long prompt with a fact buried early
src = open(ROOT / "convert.py").read() + open(ROOT / "FORMAT.md").read()
rng = random.Random(1)
filler = "\n".join(f"item {i}: value {rng.randrange(10**6)}" for i in range(400))
text = "Remember: the launch code word is 'marigold-42'.\n" + src + filler
out, t = ask(text + "\n\nWhat is the launch code word given at the very start? Answer with the word only.")
print(f"long prompt {t['prompt_n']} tokens: {t['prompt_per_second']:.0f} tok/s read, {t['predicted_per_second']:.1f} tok/s generate ->", out.strip()[:80])
qs = [("What is 17*23? Answer with the number only.", "391"), ("What is the capital of Japan? One word.", "Tokyo"),
      ("What is 1234+4321? Number only.", "5555"), ("Spell 'stressed' backwards. One word.", "desserts"),
      ("Which planet is known as the red planet? One word.", "Mars"), ("What is the square root of 144? Number only.", "12")]
with cf.ThreadPoolExecutor(4) as ex:
    res = list(ex.map(lambda q: (q[1], ask(q[0])[0].strip()), qs))
print("4 parallel requests:", sum(a.lower() in b.lower() for a, b in res), "of", len(res), "correct", [b[:12] for a, b in res])
