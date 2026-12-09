#!/usr/bin/env python3
"""Sketch: place a chain of operations on CPU, coprocessor and GPU, co-optimizing computation and communication.

Each operation runs on one device; when consecutive operations run on devices that don't share memory, the tensor
between them moves over a link. Dynamic programming over the chain finds the placement with the least total time.
The numbers are illustrative, not measured.
"""

# Devices: multiply-add throughput (per second), fixed cost per operation (launch or issue), memory they use.
DEVICES = {
    "cpu":   {"macs": 8 * 2e9,    "fixed": 0.0,    "memory": "dram"},
    "accel": {"macs": 4096 * 2e9, "fixed": 0.4e-6, "memory": "dram"},   # 4 units x 1024 MAC/cycle, shares DRAM
    "gpu":   {"macs": 60e12,      "fixed": 8e-6,   "memory": "hbm"},    # kernel launch overhead
}
# Links between memories: (latency seconds, bytes per second).
LINKS = {("dram", "hbm"): (5e-6, 25e9), ("hbm", "dram"): (5e-6, 25e9)}

def compute_time(op, dev):
    d = DEVICES[dev]
    if dev == "accel" and not op["matmul"]:
        return float("inf")                  # the coprocessor only does matmuls
    return d["fixed"] + op["macs"] / d["macs"]

def transfer_time(nbytes, src, dst):
    a, b = DEVICES[src]["memory"], DEVICES[dst]["memory"]
    if a == b:
        return 0.0
    latency, bandwidth = LINKS[(a, b)]
    return latency + nbytes / bandwidth

def place(ops, first_input_on="cpu"):
    """best[d] = (time, placement) for the ops so far, with the last one on device d."""
    best = {d: (transfer_time(ops[0]["in_bytes"], first_input_on, d) + compute_time(ops[0], d), [d]) for d in DEVICES}
    for prev, op in zip(ops, ops[1:]):
        best = {d: min((t + transfer_time(prev["out_bytes"], p, d) + compute_time(op, d), path + [d])
                       for p, (t, path) in best.items())
                for d in DEVICES}
    return min(best.values())

def layer(tokens, dim=4096, hidden=11008):
    """One transformer layer's main operations (f32 activations)."""
    act = tokens * dim * 4
    return [
        {"name": "rmsnorm",  "matmul": False, "macs": tokens * dim * 4,           "in_bytes": act, "out_bytes": act},
        {"name": "qkv",      "matmul": True,  "macs": tokens * dim * 3 * dim,     "in_bytes": act, "out_bytes": 3 * act},
        {"name": "attn",     "matmul": False, "macs": tokens * tokens * dim * 2,  "in_bytes": 3 * act, "out_bytes": act},
        {"name": "out_proj", "matmul": True,  "macs": tokens * dim * dim,         "in_bytes": act, "out_bytes": act},
        {"name": "ffn_up",   "matmul": True,  "macs": tokens * dim * 2 * hidden,  "in_bytes": act, "out_bytes": tokens * hidden * 8},
        {"name": "silu_mul", "matmul": False, "macs": tokens * hidden * 4,        "in_bytes": tokens * hidden * 8, "out_bytes": tokens * hidden * 4},
        {"name": "ffn_down", "matmul": True,  "macs": tokens * hidden * dim,      "in_bytes": tokens * hidden * 4, "out_bytes": act},
    ]

for tokens in (1, 64, 2048):
    t, path = place(layer(tokens))
    names = [op["name"] for op in layer(tokens)]
    print(f"{tokens:5} tokens: {t * 1e6:9.1f} us  " + "  ".join(f"{n}@{d}" for n, d in zip(names, path)))
