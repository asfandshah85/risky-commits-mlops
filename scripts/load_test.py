"""Load test: send N concurrent requests and report throughput and latency.

    python scripts/load_test.py --url http://localhost:8080 --requests 2000 --concurrency 20
Writes reports/load_test.json (used for the scalability slide).
"""
import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def random_commit():
    nf = random.randint(1, 30)
    return {"project": random.choice(["apache/kafka", "apache/camel", "apache/flink", "apache/hive"]),
            "fix": random.random() < 0.2, "author_date": random.randint(1514764800, 1577836800),
            "la": random.randint(0, 2000), "ld": random.randint(0, 500), "nf": nf,
            "nd": max(1, nf // 3), "ns": 1, "ent": round(random.uniform(0, max(0.0, (nf.bit_length() - 1))), 3),
            "ndev": random.randint(0, 20), "age": random.uniform(0, 300), "nuc": random.randint(0, 200),
            "aexp": random.randint(0, 5000), "arexp": random.randint(0, 3000), "asexp": random.randint(0, 2000)}


async def run(url, n, concurrency):
    sem = asyncio.Semaphore(concurrency)
    lat, errors, servers = [], 0, {}

    async with httpx.AsyncClient(base_url=url, timeout=30) as client:
        async def one():
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                r = await client.post("/predict", json=random_commit())
                lat.append((time.perf_counter() - t0) * 1000)
                if r.status_code != 200:
                    errors += 1
                s = r.headers.get("x-served-by", "direct")
                servers[s] = servers.get(s, 0) + 1

        t0 = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(n)))
        wall = time.perf_counter() - t0

    lat.sort()
    return {"url": url, "requests": n, "concurrency": concurrency, "errors": errors,
            "throughput_rps": round(n / wall, 1), "p50_ms": round(statistics.median(lat), 1),
            "p95_ms": round(lat[int(0.95 * len(lat)) - 1], 1), "p99_ms": round(lat[int(0.99 * len(lat)) - 1], 1),
            "replicas_seen": len(servers), "requests_per_replica": servers}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--label", default="run")
    a = ap.parse_args()
    res = asyncio.run(run(a.url, a.requests, a.concurrency))
    res["label"] = a.label
    print(json.dumps(res, indent=2))
    out = ROOT / "reports" / "load_test.json"
    hist = json.loads(out.read_text()) if out.exists() else []
    out.write_text(json.dumps(hist + [res], indent=2))
