I need to see an example of how to add an async coprocoessor to which 
select long-latency operations like matmul should be delegated. Transfer
instructions between main memory and coprocessor matrix registers should
be included as well as register to register ops. 

During this course we will explore not only MLIR as the standard on
which most ML compilers are built, but also the shortcomings of MLIR:

- leveraging parametrics during optimization
- leveraging control flow during optimization
- lowering to asynchronous interaction graphs
- keeping agents and humans completely "in the loop" at every step

I. Conceptual Intro

Compiler frameworks + families
- Explain why one might choose to build this on upstream mlir, on IREE, or on some other MLIR-based compiler.
Model frameworks + families
Compiler pass categories

II. Dialects

Import Dialects - dialects that mimic input model structure
Dialect Bypasses - constructs that are lost and must be re-added after import (e.g. scf)
Abstract Dialects - general purpose dialects for representing models at a mostly hardware independent way for intermediate optimization
Concrete Dialects - dialects that are architecture-aware but not necessarily device-specific
HAL Dialects - device-specific dialects

III. Accelerator Targeting

Modeling CPU, GPU, TPU, and coprocessor devices and resources
- Assume instruction encodings are to be supplied in a model.
- Show how to add coprocessor devices and resources
- Show how to add encodings
- Show how to modify an existing compiler flow that selectively delegates to the coprocessor.
- Show how tensors are mapped to global memrefs and to coprocessor regs.

Modeling instructions, operations, events, messages

IV. Workload Optimization

Targeting a single coprocessor (attached to CPU)
- Show how transfer of tensors into and out of coprocessor can be done with latency hiding.
- Show how to add costing functions to guide scheduling

Targeting a single-level coprocessor array
- Show how to shard larger ops across multiple coprocessors of roughly
64x64 elements.

Targeting a multi-level heterogenous system (CPU + GPU + coprocessors + cards/racks)
- Show how to add costing functions that co-optimized communication and computation
