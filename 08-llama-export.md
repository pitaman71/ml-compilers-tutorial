# 8. Llama 2: PyTorch to MLIR

Runs the PyTorch model to get a reference answer, then imports it into MLIR with torch-mlir at three levels.

| Step | Where | In | Out | Status |
|---|---|---|---|---|
| 1 | Mac | — | `export.py` | Not yet run |
| 2 | Docker x86 | `export.py`, `llama2.c/model.py`, `llama2.c/tokenizer.model`, `stories15M.pt` | printed reference (8 token ids, expected next token); `llama.raw.readable.mlir`, `llama.torch.readable.mlir`, `llama.linalg-on-tensors.readable.mlir`; `llama.mlir` | Not yet run |
| 3 | Mac | the three `*.readable.mlir` | — (reading) | Not yet run |
| 4 | Mac | `llama.mlir` | list of non-upstream operations (should be empty) | Not yet run |

Inputs `llama2.c/` and `stories15M.pt` come from the downloads in [02-setup.md](02-setup.md).

## Step 1: Write the export script

**Where:** Mac · **In:** — · **Out:** `export.py` in `/Users/pitaman/sand/llvm/llama-mlir`

```python
import sys, torch
sys.path.insert(0, "llama2.c")
from model import ModelArgs, Transformer
from tokenizer import Tokenizer
from torch_mlir import fx

ckpt = torch.load("stories15M.pt", map_location="cpu", weights_only=False)
m = Transformer(ModelArgs(**ckpt["model_args"]))
m.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
m.eval()
for layer in m.layers:
    layer.attention.flash = False   # explicit attention; the fused SDPA op lowers to torch-mlir's own tm_tensor dialect

tok = Tokenizer("llama2.c/tokenizer.model")
ids = tok.encode("Once upon a time, there was a little", bos=True, eos=False)[:8]
x = torch.tensor([ids])
with torch.no_grad():
    nxt = int(m(x)[0, -1].argmax())
print("tokens:", *ids)
print("expected next:", nxt, repr(tok.decode([nxt])))

for level in ["raw", "torch", "linalg-on-tensors"]:
    mod = fx.export_and_import(m, x, output_type=level, func_name="forward")
    with open(f"llama.{level}.readable.mlir", "w") as f:   # weights elided
        mod.operation.print(file=f, large_elements_limit=16)
    if level == "linalg-on-tensors":
        with open("llama.mlir", "w") as f:                 # complete, generic form for mlir-opt 22
            mod.operation.print(file=f, print_generic_op_form=True)
```

Choices in the script:

- **`weights_only=False`:** the checkpoint also holds training state, which PyTorch's safe loading mode may reject.
  Only do this with a checkpoint from a source you trust.
- **`flash = False`:** `model.py` otherwise calls `scaled_dot_product_attention`, which torch-mlir lowers to its own
  `tm_tensor` dialect that upstream `mlir-opt` doesn't know. The manual path uses plain matmuls, a causal mask and
  softmax.
- **A fixed shape of `1×8` tokens** keeps every dimension static. Dynamic length comes in part 10.
- **`func_name="forward"`:** torch-mlir's default, `main`, would clash with the C driver's `main` at link time.
- **Generic form for `llama.mlir`:** torch-mlir's nightly is built from LLVM `main` (24-dev). Generic form avoids most
  syntax differences with `mlir-opt` 22.
- **Weights become constants in the IR.** Fine at 15M parameters; larger models pass weights as function arguments.

## Step 2: Run it

**Where:** Docker x86 (`docker start -ai mlir`) · **In:** `export.py`, `llama2.c/`, `stories15M.pt` ·
**Out:** printed reference, the three `*.readable.mlir` files, `llama.mlir`

```sh
. /opt/venv/bin/activate
python export.py
```

Write down the two printed lines. Every later run of the Llama model is checked against them.

If `torch.export` rejects `model.py`'s forward method (it assigns `self.last_loss`), wrap the model in a module whose
`forward` calls it and returns only the logits.

## Step 3: Read the three levels

**Where:** Mac · **In:** the three `*.readable.mlir` files · **Out:** —

| File | Contents |
|---|---|
| `llama.raw.readable.mlir` | The ATen graph as imported from `torch.export`, in the torch dialect |
| `llama.torch.readable.mlir` | After torch-mlir's decompositions: the "backend contract", with value-semantic `!torch.vtensor` types |
| `llama.linalg-on-tensors.readable.mlir` | `linalg`, `tensor`, `arith`, `math`: the same level as `mlp.mlir` |

Follow these through the three levels:

- **RMSNorm:** `x * rsqrt(mean(x²) + eps) * weight`
- **Rotary embedding:** reshapes into real/imaginary pairs, multiplications by precomputed cos/sin tables
- **Attention:** the batch matmuls, the causal mask, softmax
- **SwiGLU feed-forward:** two matmuls, SiLU, elementwise multiply, a third matmul
- **Embedding lookup:** a gather, which appears as `tensor.extract` inside a `linalg.generic`

The torch-mlir Python package has no `torch-mlir-opt` command-line tool, so the passes between the three levels can't
be run one at a time from the shell. Building torch-mlir from source provides it.

## Step 4: Check for operations outside upstream dialects

**Where:** Mac · **In:** `llama.mlir` · **Out:** list of non-upstream operations

```sh
grep -oE '"(tm_tensor|torch_c|torch)\.[a-z_.]+"' llama.mlir | sort | uniq -c
```

The result should be empty. Anything listed is an operation `mlir-opt` 22 can't handle.
