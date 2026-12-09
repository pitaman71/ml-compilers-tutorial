#!/usr/bin/env python3
"""Prototype of the accel cost model: offload decision and register blocking for one matmul.

Usage: accel_cost.py accel-model.json M N K
"""
import json, math, sys

m = json.load(open(sys.argv[1]))
M, N, K = map(int, sys.argv[2:5])
T = m["registers"]["rows"]                       # tile edge, 64
lat = {i["name"]: i["latency"] for i in m["instruction"]}
regs, units = m["registers"]["count"], m["coprocessor"]["units"]

def cpu_cycles():
    return M * N * K / m["host"]["macs_per_cycle"]

def accel_cycles(bm, bn):
    """bm x bn output tiles per block, A and B tiles double-buffered."""
    tm, tn, tk = (math.ceil(d / T) for d in (M, N, K))      # pad every dimension to 64
    k_step = max(bm * bn * lat["mma"], (bm + bn) * lat["ld"])   # mma and dma engines overlap
    prologue = (bm + bn) * lat["ld"] + bm * bn * lat["zero"]    # first loads are not hidden
    block = prologue + tk * k_step + bm * bn * lat["st"]
    blocks = math.ceil(tm / bm) * math.ceil(tn / bn)
    return math.ceil(blocks / units) * block + m["host"]["wait_cycles"]

def feasible(bm, bn):
    return bm * bn + 2 * (bm + bn) <= regs                  # accumulators + 2 buffers of A and B

plans = sorted((accel_cycles(bm, bn), bm, bn) for bm in range(1, regs) for bn in range(1, regs) if feasible(bm, bn))
best, bm, bn = plans[0]
cpu = cpu_cycles()
print(f"{M}x{N}x{K}: cpu {cpu:,.0f} cycles; accel {best:,} cycles with {bm}x{bn} blocks "
      f"-> {'OFFLOAD' if best < cpu else 'keep on CPU'}")
for c, a, b in plans:
    print(f"    block {a}x{b}: {c:,} cycles, {a*b + 2*(a+b)} registers")
