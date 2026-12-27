"""Run INSIDE the apptainer instance: poll /health, POST /invoke (GC invoke-API flow), print timings. usage: server_smoke.py"""
import time, urllib.request, sys
base = "http://127.0.0.1:4743"; t0 = time.time()
for i in range(120):
    try:
        r = urllib.request.urlopen(base + "/health", timeout=10)
        if r.status == 200: print(f"health 200 after {time.time()-t0:.0f}s (limit ~5 min)"); break
    except Exception as e:
        time.sleep(5)
else: print("HEALTH NEVER 200"); sys.exit(1)
t = time.time(); req = urllib.request.Request(base + "/invoke", method="POST"); r = urllib.request.urlopen(req, timeout=3500)
print(f"invoke -> {r.status} in {time.time()-t:.0f}s"); sys.exit(0 if r.status == 201 else 1)
