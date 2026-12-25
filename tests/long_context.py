"""Recall over a long prompt on a running server: six part numbers hidden in llama.cpp's source, from 2% to 97% of the way in.
Usage: long_context.py [prompt tokens, default 60000]. 122000 tokens take about 9 minutes on a GTX 1080 Ti.
(They were called access codes at first. The model then sometimes refused to list them, which is not what this tests.)"""
import json, random, sys, time, urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8090"
ROOT = Path(__file__).resolve().parent.parent
size = int(sys.argv[1]) if len(sys.argv) > 1 else 60000

def post(path, data):
    r = urllib.request.Request(URL + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3000))

random.seed(5)
codes = {n: random.randint(10000, 99999) for n in ["amber", "birch", "cobalt", "dune", "ember", "fjord"]}
source = "".join(f.read_text(errors="ignore") for f in sorted((ROOT / "build/llama.cpp/src").glob("*.cpp")))
tokens = post("/tokenize", {"content": source[:size * 6]})["tokens"][:size]
assert len(tokens) == size, f"only {len(tokens)} tokens of source"

prompt, last = "", 0
for (name, code), depth in zip(codes.items(), [0.02, 0.2, 0.4, 0.6, 0.8, 0.97]):
    at = int(depth * size)
    prompt += post("/detokenize", {"tokens": tokens[last:at]})["content"] + f"\n// NOTE: the part number of the {name} widget is {code}.\n"
    last = at
prompt += post("/detokenize", {"tokens": tokens[last:]})["content"]
prompt += ("\n\nThe source above contains NOTE comments with part numbers of widgets. List the part number of each of: "
           + ", ".join(codes) + ". Answer with name: number lines only.")

start = time.time()
r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}], "max_tokens": 3000, "temperature": 0})
answer, t = r["choices"][0]["message"]["content"] or "", r["timings"]
found = [n for n, c in codes.items() if str(c) in answer]
print(f"{t['prompt_n']} tokens: {t['prompt_per_second']:.0f} tok/s read, {t['predicted_per_second']:.1f} tok/s generated, "
      f"{time.time() - start:.0f} s, recalled {len(found)} of {len(codes)}")
if len(found) != len(codes):
    print("answer:", answer[:500] or "none, ended by " + r["choices"][0]["finish_reason"])
sys.exit(len(found) != len(codes))
