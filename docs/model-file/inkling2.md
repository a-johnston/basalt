# Inkling 2 Mini pack

The packs (`Inkling-2-Mini-NVFP4-DQ8.basalt` and `Inkling-2-Mini-NVFP4-MX8.basalt`) come from Thinking Machines Lab's official release alone
([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0): both safetensors files
(`model` and the DSpark drafter `mtp`), `config.json`, `hf_quant_config.json`, the tokenizer files and the chat template. No other
input. [checkpoint_inkling2.py](../../tools/convert/checkpoint_inkling2.py) is what `convert.py --checkpoint` runs on a checkpoint of
model type `inkling2_loop`; `--drafter` and `--head` do not apply (the drafter is in the release).

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir Inkling-2-Mini
python3 tools/convert/convert.py --checkpoint Inkling-2-Mini --out Inkling-2-Mini-NVFP4-MX8.basalt --name "Inkling 2 Mini"
```

- `experts` and `experts.layout`: the routed experts of each of the 24 layers, 128 to a layer, one blob per expert in the order
  `[gate | up | down]` (the checkpoint's `w13` rows alternate gate and up; they are separated). `experts.layout` is a text file with
  one `layer gu_type d_type offset blob_bytes` line per layer after a header line.
  - Layers 0 to 19 (the release's NVFP4): NVFP4 (type 40) blobs. The E2M1 codes and the E4M3 scale of every 16
    values move bit for bit, the nibbles regrouped into 64-value blocks; the blob ends in an FP32 tail `{s_gate, s_up, s_down, 0}`
    with `s = amax / outer_scale_denominator` of the expert's matrices (gate and up share one `s`, from `w13`).
  - Layers 20 to 23 (the release's MXFP8), MX8 pack: MXFP8 (type 46) blobs, no tail: 128-value blocks of four
    UE8M0 scales then 128 E4M3 codes (132 bytes), the release's own bits.
  - The same layers in the DQ8 pack: Q8_0 blobs, no tail (34 bytes per 32 values). Each value is its E4M3 code times
    2^(UE8M0 - 127) in ggml's reference Q8_0 rounding; one Q8_0 block is one MXFP8 block. Rounding error:
    [precision](../precision/inkling2.md). `convert.py` writes the MX8 form; both load.
  - The engine reads a row of an expert 256 values at a time, so it allocates each layer's experts with `mmq::read_past_bytes`
    extra zeroed bytes after the last blob; the file holds none.
- `gguf`: every other text tensor in llama.cpp-style names. The attention projections (q, k, v, relative-bias, gate, sink,
  output) and the k and v short convolutions' weight projections Q8_0 (ggml's reference rounding of the BF16 values); the token embedding and the output head BF16 as stored, their
  padded rows past the real vocabulary (200,058 of 201,024) dropped, the engine rounding the head to Q8_0 as it loads; the loop
  controllers BF16 as stored; norms, the block-residual and message queries, the router and its bias, the short-convolution taps,
  the relative-bias tables and the clip scales F32 (exact). The drafter's tensors are in it as `dspark.*`, BF16 and F32 as stored.
- `vision/mmproj`: the vision tower as llama.cpp's clip GGUF (projector `inkling2v`), BF16 and F32 as stored.
- `tokenizer/*` and `meta`: the release's tokenizer files and chat template, its geometry (24 layers, the prelude, core and coda
  ranges, the loop's passes, the experts) and its license; the pretokenizer is the checkpoint's o200k split.
- Every rounding is deterministic and runs once, in pieces by
  worker processes. How each tensor rounds and what it costs in quality: [precision](../precision/inkling2.md).

## Inkling 2 Mini GGUF pack (`inkling2x`)

A second Inkling 2 backend, `inkling2x` (`src/models/inkling2x`), runs packs of community quants: from a
llama.cpp GGUF of `inkling2_loop` (Inkling 2 Mini; llama.cpp's converter from
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)). Nothing is requantized: every tensor
keeps its GGUF bytes and name.

```sh
python3 tools/convert/convert.py --gguf Inkling-2-Mini-IQ3_XXS.gguf --out Inkling-2-Mini-IQ3_XXS-test.basalt
python3 tools/convert/convert.py --verify Inkling-2-Mini-IQ3_XXS-test.basalt --gguf Inkling-2-Mini-IQ3_XXS.gguf
```

- `dense`, `dense.index`, `gguf`: as the DeepSeek pack. The 24 stored layers only: the loop runs the core again from the same
  tensors.
- `experts`, `experts.layout` (v5): one row per layer from llama.cpp's fused `ffn_gate_up_exps` (the gate's rows first, so an
  expert's slice is already `[gate | up]`) and `ffn_down_exps`.
- `meta`: `arch` `inkling2x` and `general.architecture` `inkling2x` in `gguf_kv` (the backend's name; the keys keep the
  GGUF's `inkling2_loop.*` prefix), `geometry` (those keys, the loop's among them), `license` (Apache-2.0 with its
  text, which the release requires in every copy). `vision` and `mtp` are null.

## Inkling 2 Mini EXL3 pack (`inkling2x`)

From an EXL3 checkpoint of Inkling 2 Mini (the SAGE REXL3 quants), over a GGUF-route pack of the same model for its tokenizer,
GGUF metadata and tensor table (`tools/convert/exl3_inkling2x.py`):

```sh
python3 tools/convert/convert.py --sections-from Inkling-2-Mini-IQ3_XXS-test.basalt --exl3 Inkling-2-Mini-SAGE-REXL3-2.92bpw \
    --out Inkling-2-Mini-SAGE-REXL3-2.92bpw.basalt
```

- `experts`, `experts.layout` (v8): each expert its own row, `layer expert gu_type d_type offset blob_bytes`, since a mixed-rate
  quant gives each expert its own gate/up and down bitrates (2 to 4 bpw in the 2.92 bpw quant). A blob is the checkpoint's three
  trellises, tiles reordered output-major, and its six fp16 vectors, as in the
  [Flash-Next EXL3 pack](../model-file.md#flash-next-exl3-pack).
- `gguf`: every other tensor under the base pack's names and shapes, in llama.cpp's forms: the EXL3 projections and head computed
  in double and stored once as Q8_0 (the head's padding rows past the vocabulary dropped), the BF16 projections the engine
  multiplies (sinks, the convolutions' input taps) as Q8_0, the token embedding as BF16, the rest as F32 (the convolutions'
  taps squeezed, a full layer's static taps reversed, the relative-bias tables transposed, the loop's cross-pass queries
  stacked per core layer). The checkpoint's BF16 and F32 tensors equal the official checkpoint's bit for bit.
- `meta.exl3`: the experts' rates (`gate-up/down bpw -> experts`) and how the dense tensors were made.
- `dspark/gguf` (optional): the DSpark drafter the checkpoint ships (`mtp.safetensors`, with the `mtp_config` of the
  `config.json` beside it), attached to a pack that exists (`tools/convert/dspark_inkling2x.py`): the projections and MLPs as
  Q8_0, the norms, mask row, feature weights and the Markov head's recurrent projection as F32, its token table as BF16, and its
  output folded through the pack's own head in double (BF16). `meta.dspark` holds the config and each tensor's offset; 477 MiB
  for the official drafter. With it the engine drafts (`--spec`); `--spec 0` leaves it unloaded.

```sh
python3 tools/convert/convert.py --dspark Inkling-2-Mini/mtp.safetensors --into Inkling-2-Mini-SAGE-REXL3-2.92bpw.basalt \
    --undo-dir DIR
```
