"""Overlapping requests of mixed lengths on a running server. Reproduced the crash that patches/5-draft-rollback.patch
fixes in about 35 seconds. Usage: overlap.py [requests] [workers] [max tokens] [seed]"""
import json, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

n, workers, max_tokens, seed = [int(a) for a in sys.argv[1:]] + [24, 4, 1600, 1][len(sys.argv) - 1:]
random.seed(seed)
TASKS = [
    "Write a Python class for an LRU cache with tests.",
    "Repeat this list ten times exactly: alpha, beta, gamma, delta, epsilon, zeta, eta, theta.",
    "Write a C program that parses CSV with quotes.",
    "Tell a story about a lighthouse keeper.",
    "Write out the numbers from 1 to 150, one per line.",
    "Solve step by step: how many integers below 1000 are divisible by 3 or 5 but not 15?",
    "Rewrite this function three times with small changes:\ndef f(a, b):\n    total = 0\n    for x in a:\n"
    "        if x in b:\n            total += x\n    return total\n",
]

def job(i):
    prompt = TASKS[i % len(TASKS)]
    if random.random() < 0.7:
        prompt += " Context, ignore it: " + " ".join(str(random.randrange(9999)) for _ in range(random.choice([0, 20, 300, 900])))
    return prompt, random.choice([max_tokens // 4, max_tokens // 2, max_tokens])

errors, tokens = [], []
def run(j):
    if errors:
        return
    body = json.dumps({"messages": [{"role": "user", "content": j[0]}], "max_tokens": j[1]}).encode()
    try:
        r = urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions", body, {"Content-Type": "application/json"})
        tokens.append(json.load(urllib.request.urlopen(r, timeout=900))["usage"]["completion_tokens"])
    except Exception as e:
        errors.append(repr(e))

jobs = [job(i) for i in range(n)]
start = time.time()
with ThreadPoolExecutor(workers) as ex:
    list(ex.map(run, jobs))
print(f"FAILED: {errors[0]}" if errors else "ok", f"{len(tokens)}/{n} requests, {sum(tokens)} tokens, {sum(tokens) / (time.time() - start):.1f} tok/s together")
sys.exit(bool(errors))
