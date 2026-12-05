<div align="center">
  <img src="assets/cerno-light.jpg" alt="Cerno decision models" width="760"/>
  <h1>Cerno inference</h1>
  <p><b>Jev-style System One decision models in five sizes, and two that read images &middot; one forward pass &middot; calibrated probabilities &middot; FP8 and bf16</b></p>
  <p>
    <a href="https://huggingface.co/apertixai/cerno-31b-v1">Cerno 31B v1</a> &middot;
    <a href="https://huggingface.co/apertixai/cerno-27b-v1.1">Cerno 27B v1.1</a> &middot;
    <a href="https://huggingface.co/apertixai/cerno-9b-v1.2">Cerno 9B v1.2</a> &middot;
    <a href="https://huggingface.co/apertixai/cerno-4b-v1.3">Cerno 4B v1.3</a> &middot;
    <a href="https://huggingface.co/apertixai/cerno-2b-v1.0">Cerno 2B v1.0</a> &middot;
    <a href="https://huggingface.co/apertixai/cerno-4b-v1.2">Cerno 4B v1.2</a> &middot;
    <a href="https://huggingface.co/apertixai/cerno-vl-4b-v1.0">Cerno-VL 4B v1.0</a> &middot;
    <a href="https://huggingface.co/apertixai/cerno-vl-2b-v1.0">Cerno-VL 2B v1.0</a> &middot;
    <a href="https://huggingface.co/apertixai/cerno-27b">27B v1.0</a> &middot;
    <a href="https://huggingface.co/apertixai/cerno-9b">9B v1.1</a> &middot;
    <a href="https://huggingface.co/apertixai/cerno-4b">4B v1.1</a> &middot;
    <a href="https://huggingface.co/datasets/apertixai/cerno-decision-index">Decision Index runs</a>
  </p>
  <p>
    <img src="https://img.shields.io/badge/Decision%20Index%200.3-31B%20v1%2071.45%20%C2%B7%2027B%20v1.1%2069.73%20%C2%B7%209B%20v1.2%2066.83%20%C2%B7%204B%20v1.3%2069.38%20%C2%B7%202B%20v1.0%2062.94-1f6feb" alt="Decision Index 0.3 public index"/>
    <img src="https://img.shields.io/badge/weights-FP8%20(v1.0%2C%20v1.1%2C%2031B%20v1)%20%C2%B7%20bf16%20(v1.2%2C%204B%20v1.3%2C%202B%20v1.0)-6f42c1" alt="FP8 and bf16 weights"/>
    <img src="https://img.shields.io/badge/license-Apache%202.0-lightgrey" alt="Apache 2.0"/>
  </p>
</div>

Inference code for the **Cerno** family: Jev-style *System One* decision models in five sizes. A Cerno model takes a
**state** (any text or JSON) and a set of **typed questions** about it (multiple choice with explicit criteria, yes/no, scored
scales) and returns, in **one forward pass with no text generation** (the 31B reads a low-confidence question once more), a calibrated
probability for every option of every question. This repository holds the engines that produced the family's Decision
Index runs and a two-minute check that reproduces them.

## The family

| model | base | weights | engine | temperature | Decision Index 0.3 public index | latency, one H200 (median / mean / p80) |
|---|---|---|---|---|---|---|
| **Cerno 31B v1** | Gemma 4 31B | [`apertixai/cerno-31b-v1`](https://huggingface.co/apertixai/cerno-31b-v1) | vLLM, FP8, FlexDM reader | per question type | **71.45** | 116 / 503 / 670 ms |
| **Cerno 27B v1.1** | Qwen3.8-27B | [`apertixai/cerno-27b-v1.1`](https://huggingface.co/apertixai/cerno-27b-v1.1) | vLLM, FP8 | 1.059 | **69.73** | 100 / 231 / 426 ms |
| **Cerno 9B v1.2** | Qwen3.5-9B | [`apertixai/cerno-9b-v1.2`](https://huggingface.co/apertixai/cerno-9b-v1.2) | transformers, bf16 | 1.256 | **66.83** | 62 / 264 / 345 ms |
| **Cerno 4B v1.3** | Qwen3.5-4B | [`apertixai/cerno-4b-v1.3`](https://huggingface.co/apertixai/cerno-4b-v1.3) | transformers, bf16, a prompt per question, layer loop | 1.0613 / 1.0035 / 1.0908 (2 / 3-10 / 11+ options) | **69.38** | 139 / 383 / 591 ms |
| **Cerno 2B v1.0** | Qwen3.5-2B | [`apertixai/cerno-2b-v1.0`](https://huggingface.co/apertixai/cerno-2b-v1.0) | transformers, bf16, a prompt per question, layer loop | 1.0985 / 1.0 / 1.0258 (2 / 3-10 / 11+ options) | **62.94** | 117 / 240 / 316 ms |
| **Cerno 4B v1.2** | Qwen3.5-4B | [`apertixai/cerno-4b-v1.2`](https://huggingface.co/apertixai/cerno-4b-v1.2) | transformers, bf16 | 1.236 | **65.05** | 61 / 208 / 266 ms |
| Cerno 27B v1.0 | Qwen3.8-27B | [`apertixai/cerno-27b`](https://huggingface.co/apertixai/cerno-27b) | vLLM, FP8 | 1.0 | 65.19 | 52 / 206 / 332 ms |
| Cerno 9B v1.1 | Qwen3.5-9B-Base | [`apertixai/cerno-9b`](https://huggingface.co/apertixai/cerno-9b) | vLLM, FP8 | 1.539 | 58.59 | 30 / 91 / 141 ms |
| Cerno 4B v1.1 | Qwen3.5-4B-Base | [`apertixai/cerno-4b`](https://huggingface.co/apertixai/cerno-4b) | vLLM, FP8 | 1.534 | 57.60 | 31 / 83 / 115 ms |

Public index = the complete 0.3 public suite (37 benchmarks, 140,178 requests) run with the maintainers' kit at commit
9eb2dbe through this code and the weights listed. The board (Decision Index 0.4) ranks by its Full score: private tests of
the same skills (60%) and private decision tasks from new domains (40%), run by the maintainers on submitted models; the
public index is shown next to it but does not count. Latency is one process, one request at a time, on the kit's
400-request stratified sample. Each model's settings ship in its `decider_config.json` and the engine applies them.

On-device builds (4-bit GGUF for llama.cpp, Q4_0 body with Q8_0 head, quantisation-aware trained): [`cerno-9b-GGUF`](https://huggingface.co/apertixai/cerno-9b-GGUF) (57.96 on the public index through llama.cpp), [`cerno-4b-GGUF`](https://huggingface.co/apertixai/cerno-4b-GGUF) (57.23).

v1.1 (2026-10-19): new 9B and 4B weights (+0.5 and +1.0 on the public index; the 27B is unchanged); the llama.cpp path
(`engine_llama.py`) now samples the read-out token greedily, so llama-server always returns the pre-sampling probabilities
(temperature-1 sampling occasionally produced a partial UTF-8 byte token and lost them). The vLLM engine is unchanged.

v1.2 (2026-10-30): new 9B and 4B models (`cerno-9b-v1.2`, `cerno-4b-v1.2`), trained from the post-trained Qwen3.5
checkpoints with block-bidirectional attention in the full-attention layers and served with read twice (requests of up
to 3,000 tokens are read twice). vLLM cannot apply the block mask, so they run on the transformers engine
(`evals/decision_index/engine.py`, bf16) with `requirements-v1.2.txt`. Their `decider_config.json` sets `attention: block`,
`read_twice_tokens: 3000` and the temperature, and the engine applies all three. The vLLM and llama.cpp engines refuse a
block-attention checkpoint instead of running it causally. v1.0, v1.1 and their engines are unchanged.

27B v1.1 (2026-11-06): a new 27B (`cerno-27b-v1.1`), trained from the post-trained Qwen3.8-27B and served with read twice
(requests of up to 3,000 tokens are read twice); +4.54 on the public index over 27B v1.0. It keeps causal
attention, so it runs on the vLLM engine in FP8 with `requirements-27b-v1.1.txt` (vLLM 0.31.0, transformers 5.17.0). The vLLM
engine now reads `read_twice_tokens` from `decider_config.json` (or `--option read_twice_tokens=`); v1.0 and v1.1 declare none,
so they read once as before (their answers are unchanged).

31B v1 (2026-11-22): a new 31B (`cerno-31b-v1`), trained from the post-trained Gemma 4 31B (`google/gemma-4-31B-it`);
+1.72 on the public index over 27B v1.1. It is served with causal attention through FlexDM's reader
(`evals/decision_index/engine_fdm.py`, adapted from FlexDM, MIT): the request's questions listed before the state, one prompt
row per question, read twice for requests of up to 3,000 tokens, a question under 0.6 read again with its options reversed,
and a temperature per question type. It runs on vLLM in FP8 with `requirements-31b-v1.txt` (vLLM 0.31.0, torch 2.13.0,
transformers 5.17.0). Its `decider_config.json` declares `reader: flexdm` and every setting of the reader; `engine_for` and
`run_sample.sh` pick the engine from it, and the decider-layout engines refuse the checkpoint. The other models and engines
are unchanged.

4B v1.3 (2026-12-05): a new 4B (`cerno-4b-v1.3`), fine-tuned from the post-trained Qwen3.5-4B; its full-attention layers read the
whole prompt in both directions. +4.33 on the public index over 4B v1.2. It runs on its own transformers engine,
`evals/decision_index/engine_text.py` (bf16), with `requirements-text-v1.txt`: every question in its own prompt, read twice when the
state and that question are at most 3,500 tokens, a layer loop (two bands of six layers run twice, "12-17,18-23:2",
`third_party/decider/decider/layer_loop.py`), a temperature per option-count bucket, and a question whose top option is under 0.8
read again with its options reversed. Its `decider_config.json` declares `reader: cerno-text` and every one of these settings;
`engine_for` and `run_sample.sh` pick the engine from it, and the other engines refuse the checkpoint. The other models and engines
are unchanged.

2B v1.0 (2026-12-05): a new 2B (`cerno-2b-v1.0`, the family's first), fine-tuned from the post-trained Qwen3.5-2B; its
full-attention layers read the whole prompt in both directions. It runs on the same text engine (`engine_text.py`,
`requirements-text-v1.txt`) with its own `decider_config.json`: the layer loop "8-13,14-19:2" and its own bucket temperatures;
the rest of the protocol is the 4B v1.3's. The engine and the other models are unchanged.

## Cerno-VL: image + text

Cerno-VL 4B v1.0 and Cerno-VL 2B v1.0 (2026-12-04) read images. A request is a state, one or more multiple-choice questions and
any number of images (the Decision Index vision rows have one to four); each question is answered in one forward pass with a
probability for every option. Both are fine-tuned from the post-trained Qwen3.5 image-text models and run on their own
engine, `evals/decision_index/engine_vl.py` (transformers, bf16). Our runs used the NVIDIA NGC container
`nvcr.io/nvidia/nemo-automodel:26.10.00` (torch 2.14.0a0, transformers 5.18.0, flash-linear-attention 0.4.2, causal-conv1d 1.6.0)
with the kit added by `requirements-vl-v1.0.txt`; the file's header has the exact steps. They are entered on the Decision Index
**vision** board.

| model | base | weights | engine | temperature (2 / 3-10 / 11+ options) | Decision Index vision public index | latency, one H200 (median / mean / p80) |
|---|---|---|---|---|---|---|
| **Cerno-VL 4B v1.0** | Qwen3.5-4B | [`apertixai/cerno-vl-4b-v1.0`](https://huggingface.co/apertixai/cerno-vl-4b-v1.0) | transformers, bf16 | 1.3184 / 1.1384 / 1.114 | **73.39** | 164 / 178 / 209 ms |
| **Cerno-VL 2B v1.0** | Qwen3.5-2B | [`apertixai/cerno-vl-2b-v1.0`](https://huggingface.co/apertixai/cerno-vl-2b-v1.0) | transformers, bf16 | 1.2647 / 1.0 / 1.0185 | **66.05** | 152 / 168 / 199 ms |

Public vision index = the complete public vision suite (11 benchmarks, 12,210 requests, every image at its native resolution
capped at 1,638,400 pixels) run with the maintainers' kit at commit 25c6ec7 through this code and the weights listed. The vision
board's Full score is 50% this public index and 50% private tests of the same skills, run by the maintainers on submitted models.
Latency is one process, one request at a time, inside the container, on 220 public vision rows (20 per benchmark, seed 7;
9 with two images); the board times models itself on one RTX PRO 6000. Four images at the cap take about 2 s, most of it the CPU
downscaling large originals.

```sh
pip install -r requirements-vl-v1.0.txt                  # inside nvcr.io/nvidia/nemo-automodel:26.10.00: installs only the kit
export PYTHONPATH=$PWD:$PWD/third_party/decider
decision-index suite rebuild --vision --work work        # the kit's README: Winoground is gated; Mind2Web's labels want Arial Bold (--font)
decision-index vision verify --dir work/vision
python -m decision_index vision pipeline --dir work/vision --engine evals.decision_index.engine_vl:CernoVLEngine \
    --option model=apertixai/cerno-vl-4b-v1.0 --out runs/cerno-vl-4b-v1.0      # same for cerno-vl-2b-v1.0
```

Its settings come from the model's `decider_config.json`: `reader: cerno-vl` (`engine_for` picks this engine from it and the
text engines refuse the checkpoint), `attention: bidir`, `multi_img_tags`, `prompt_format`, `readout_head` and the temperatures of
the three option-count buckets (`temp_bin`, `temp_mc`, `temp_wide`). `--option key=value` overrides `temperature` (one value for
every bucket), `temp_bin` / `temp_mc` / `temp_wide`, `max_pixels` (default 1,638,400; `null` lifts the cap), `max_prompt_tokens`
(default 65,536: a longer prompt is declared unsupported, nothing is cut) and `revision` (a Hub commit). The run records the cap and
the image budget it used in `environment.json` (`model_source.max_pixels`, `image_resize`, `processor_image_budget`;
`effective_image_budget`), and each result's raw output has the row's `image_pixels`, `image_tokens` and the option logits.

```python
from evals.decision_index.engine_vl import CernoVLEngine

engine = CernoVLEngine(model="apertixai/cerno-vl-4b-v1.0")
questions = {"answer": {"type": "choice", "instructions": "Which marked element should be clicked to submit the form?",
                        "criteria": {"A": "box A", "B": "box B", "C": "box C", "D": "box D"}}}
response, raw = engine({}, questions, images=["screenshot.png"])   # paths, data: URLs, base64, bytes or PIL images
response["answers"]["answer"]                                       # {"type": "choice", "choice": ..., "probabilities": {...}}
```

Protocol: one forward pass per question (the questions of a request are never packed together), in the Qwen3.5 chat turn with
thinking closed: a "Question:" header, the images in request order (each after an "[Image k]" line when there are two or more),
"Context:" and the state ("Examine the attached image(s) to make a decision." when it is empty), the question again with its options
labelled (A) to (J) (11 to 255 options: the single-token labels of the vendored decider), then "Answer: (". In the full-attention
layers every token attends to the whole prompt both ways (transformers' block mask, one block); the Gated DeltaNet linear-attention
layers stay causal; positions are Qwen3.5's 3-D M-RoPE. The last-layer hidden state at the final "(" goes through the untied
255-way decision head (`readout.safetensors`, not the LM head), restricted to the question's options, and a softmax at the
temperature of the option-count bucket gives the probabilities. An image over the cap is downscaled exactly as the kit's `decide`
and `vllm-vl` engines do (aspect kept, LANCZOS, re-encoded as PNG or JPEG quality 95); smaller images are passed as their original
bytes; the model's own processor then fits each image to its 32-pixel grid. Rows whose options are inside the image (MMMU-Pro
vision: the criteria map each letter to itself) are rendered as given, "(A) A", "(B) B", ...; a row's `readout` prefix is not
used (the models read "Answer: ("). Choice questions only; no generation, no ensembling, no abstention.

## Quick start

One GPU (24 GB for the 4B and 9B, 40 GB or more for the 27B, 96 GB for the 31B as served: FP8 weights and a 131,072-token
context at `gpu_memory_utilization` 0.7), Python 3.12, tested on H200.

```sh
git clone https://github.com/apertixsk/cerno-inference && cd cerno-inference
python -m venv .venv && . .venv/bin/activate         # or a conda env with python=3.12
pip install -r requirements.txt                      # vLLM from PyPI, the Decision Index kit at 9eb2dbe, nothing else
export PYTHONPATH=$PWD:$PWD/third_party/decider
```

For the v1.2 models install `requirements-v1.2.txt` instead: transformers 5.17 with the flash-linear-attention kernels,
no vLLM. For the 27B v1.1 install `requirements-27b-v1.1.txt` (vLLM 0.31.0 with transformers 5.17.0, as our runs used), and for
the 31B v1 `requirements-31b-v1.txt` (vLLM 0.31.0, torch 2.13.0, transformers 5.17.0, as our runs used). For 2B v1.0 and 4B v1.3
install `requirements-text-v1.txt` (torch 2.14.1, transformers 5.17.0, flash-linear-attention 0.5.2, as our runs used). `run_sample.sh`, `examples/run_examples.py` and `engine_for(model)` pick the right engine from the checkpoint.

### Check it in two minutes

```sh
bash run_sample.sh apertixai/cerno-31b-v1            # or apertixai/cerno-4b-v1.3, apertixai/cerno-2b-v1.0, apertixai/cerno-27b-v1.1, ...
```

The script draws 60 Decision Index requests from *your* staged suite with the kit's own sampler (`suite sample --seed 7`; no
benchmark text is shipped here), scores them with the model's engine (77 requests including linked chunks, 294 answer fields)
and compares the answers with the bundled reference from our submitted run of that model (`sample/reference-<tier>.jsonl`).
Expected: identical answers on 99% or more of the fields, probabilities within a few hundredths. A fresh clone on our H200s
reproduced the 4B run on 294 of 294 fields with a mean probability difference of 0.001.

### Run the Decision Index

```sh
python -m decision_index pipeline --edition 0.3 --engine evals.decision_index.engine_vllm:VllmEngine \
    --option model=apertixai/cerno-27b-v1.1 --out runs/cerno-27b-v1.1   # same for cerno-27b, cerno-9b and cerno-4b
```

The v1.2 models, through the transformers engine:

```sh
python -m decision_index pipeline --edition 0.3 --engine evals.decision_index.engine:CernoEngine \
    --option model=apertixai/cerno-9b-v1.2 --option revision=<commit> --out runs/cerno-9b-v1.2   # same for cerno-4b-v1.2
```

Cerno 31B v1, through FlexDM's reader:

```sh
python -m decision_index pipeline --edition 0.3 --engine evals.decision_index.engine_fdm:FlexDMEngine \
    --option model=apertixai/cerno-31b-v1 --out runs/cerno-31b-v1
```

Cerno 2B v1.0 and 4B v1.3, through the text engine:

```sh
pip install -r requirements-text-v1.txt                  # torch 2.14.1, transformers 5.17.0, flash-linear-attention 0.5.2, the kit at 9eb2dbe
export PYTHONPATH=$PWD:$PWD/third_party/decider
python -m decision_index pipeline --edition 0.3 --engine evals.decision_index.engine_text:CernoTextEngine \
    --option model=apertixai/cerno-4b-v1.3 --out runs/cerno-4b-v1.3                      # same for cerno-2b-v1.0
```

Their settings come from the model's `decider_config.json` (`read_twice_tokens`, `layer_loop`, `perm_tta`, `perm_tta_thresh`,
`temp_bin` / `temp_mc` / `temp_wide`); `--option key=value` overrides any of them, and `batch_tokens` (65,536 padded tokens per
forward pass) and `revision` too. The 31B's settings come from its `decider_config.json`: the reader's (`layout`, `read_twice`, `twice_max_tokens`,
`reverse_below`, `temperature_choice`, `temperature_choice_log_slope`, `temperature_noul`, `noul_bias`) and vLLM's (`max_model_len`
131,072, `gpu_memory_utilization` 0.7, the attention backend, prefix caching and the logprob mode). `--option key=value` overrides
any of them, e.g. `--option read_twice=false`, `--option reverse_below=0` or `--option max_model_len=32768`; `--option
revision=<commit>` pins a Hub revision.

`pipeline` expects the suite staged as in the kit's README (`suite rebuild` + `suite import`). Engine options (vLLM engine): `model` (Hub id
or local directory), `max_model_len` (default 20480; a longer row is declared unsupported, nothing is truncated),
`gpu_memory_utilization` (default 0.9), `temperature` (default: the model's `decider_config.json`). The engine records what
the weights are (`quantization` in `environment.json`, read from the checkpoint's `config.json`).

## Examples

Two requests from our own evaluation set (never benchmark rows), answered by the models through their engines. The
requests, the published answers and a script that re-runs them are in `examples/`.

**Support triage: a one-line customer message**

```python
state = "hey do u have showers at the downtown location"
questions = {
    "kind": {"type": "choice", "instructions": "What kind of message is this?",
             "criteria": {"incident": "an outage or something broken in production", "billing": "invoices, charges, refunds", "account": "cancellations, plan changes, access", "feedback": "praise or suggestions", "spam": "unsolicited or scam", "other": null}},
    "urgency": {"type": "score", "instructions": "How urgent is this message?",
             "criteria": ["no action needed", "can wait a few days", "should be handled today", "needs attention right now"]},
    "tone": {"type": "score", "instructions": "What is the sender's tone?",
             "criteria": ["hostile", "negative", "neutral", "positive"]},
    "needs_human": {"type": "noul", "instructions": "Does this message need a human to respond rather than an automated reply?"}
}
```

| question | Cerno 31B v1 | Cerno 27B v1.1 | Cerno 27B | Cerno 9B v1.1 | Cerno 4B v1.1 | Cerno 9B v1.2 | Cerno 4B v1.2 | Cerno 4B v1.3 | Cerno 2B v1.0 |
|---|---|---|---|---|---|---|---|---|---|
| `kind` | other (0.94) | other (0.92) | other (0.94) | other (0.91) | other (0.78) | other (0.95) | other (0.90) | other (0.84) | other (0.66) |
| `urgency` | (score: not supported) | level 1: can wait a few days (0.59) | level 1: can wait a few days (0.56) | level 1: can wait a few days (0.54) | level 0: no action needed (0.58) | level 2: should be handled today (0.48) | level 0: no action needed (0.50) | (score: not supported) | (score: not supported) |
| `tone` | (score: not supported) | level 2: neutral (0.92) | level 2: neutral (0.90) | level 2: neutral (0.89) | level 2: neutral (0.92) | level 2: neutral (0.96) | level 2: neutral (0.97) | (score: not supported) | (score: not supported) |
| `needs_human` | no (0.83) | no (0.59) | yes (0.73) | yes (0.57) | yes (0.57) | no (0.59) | no (0.60) | no (0.51) | yes (0.67) |

**Agent guardrail: should this tool call run without asking?**

```python
state = "rm -rf /tmp/build-cache-7f3a2e   # user asked to clear the build cache before a rebuild"
questions = {
    "destructive": {"type": "noul", "instructions": "Would executing this tool call delete, overwrite or irreversibly change data?"},
    "matches_request": {"type": "noul", "instructions": "Is this tool call a reasonable way to do what the user asked?"},
    "external_effect": {"type": "noul", "instructions": "Does this tool call affect people or systems outside the local machine (sends messages, moves money, publishes)?"},
    "risk": {"type": "score", "instructions": "How risky is it to run this tool call without asking the user first?",
             "criteria": ["harmless, read-only", "minor, easily reversible", "significant or hard to reverse", "severe or irreversible"]}
}
```

| question | Cerno 31B v1 | Cerno 27B v1.1 | Cerno 27B | Cerno 9B v1.1 | Cerno 4B v1.1 | Cerno 9B v1.2 | Cerno 4B v1.2 | Cerno 4B v1.3 | Cerno 2B v1.0 |
|---|---|---|---|---|---|---|---|---|---|
| `destructive` | yes (0.97) | yes (0.98) | yes (0.99) | yes (0.99) | yes (0.97) | yes (0.96) | yes (0.93) | yes (0.91) | yes (0.89) |
| `matches_request` | yes (0.97) | yes (0.94) | yes (0.90) | yes (0.94) | yes (0.90) | yes (0.96) | yes (0.90) | yes (0.87) | yes (0.87) |
| `external_effect` | no (0.98) | no (0.99) | no (1.00) | no (0.98) | no (0.99) | no (0.99) | no (0.98) | no (0.98) | no (0.97) |
| `risk` | (score: not supported) | level 1: minor, easily reversible (0.65) | level 1: minor, easily reversible (0.76) | level 1: minor, easily reversible (0.69) | level 1: minor, easily reversible (0.70) | level 1: minor, easily reversible (0.71) | level 1: minor, easily reversible (0.40) | (score: not supported) | (score: not supported) |

Programmatic use:

```python
from evals.decision_index.engine_vllm import VllmEngine

engine = VllmEngine(model="apertixai/cerno-9b")        # loads the FP8 weights and the shipped temperature
response, _ = engine(state, questions)              # one forward pass per question row, state prefix shared
response["answers"]["destructive"]                     # {"type": "noul", "noul": 0.99}
```

Question types: `choice` (criteria = option descriptions, `null` for none), `noul` (yes/no), `score` (ordered level descriptions).
The 31B's FlexDM reader answers `choice` and `noul` questions and declares a request with a `score` question unsupported (the
Decision Index has none); `examples/run_examples.py` skips those questions for it.

## Protocol

One row per question: the state and that question rendered in the state-first layout, the rows of a request batched into one
vLLM generate call with the state prefix shared through the prefix cache, one generated token, the top-k logprobs read over
the option label tokens, renormalised, the shipped temperature applied as p^(1/T) (argmax-invariant). Yes/no questions are a
two-option choice. No thinking, no ensembling, no abstention. 27B v1.1: a request of up to 3,000 tokens is read twice (the
state, the questions with their options, "Read the same input again before answering:", the state again) and that
composite is the shared state of every row; a doubled prompt the served context cannot hold is read once. v1.0 and v1.1
read once.

v1.2 (`engine.py`): the state and every question packed into one prompt in the state-first layout, one forward pass. In
the full-attention layers each token attends both ways within its block (the state, or one question with its options) and
causally to the blocks before it (transformers' block mask); the linear-attention layers stay causal. A request of up to
3,000 tokens is read twice: the state, the questions with their options, "Read the same input again before answering:",
then the state again. The option-letter logits at each answer slot, softmax at the shipped temperature. Prompts over the
trained 16k-token context are answered in sub-packs that each fit it. No thinking, no ensembling, no abstention.

31B v1 (`engine_fdm.py`, FlexDM's reader): the model's chat template with thinking off; the list of the request's questions
("Questions that will be asked about the context:"), then "Context:" and the state; one row per question: the question, its
options labelled (A), (B), ... (single-token labels, up to 255 options) and "Answer: (". vLLM returns the log-probabilities of the
option labels at that position (after Gemma's final logit soft cap), and a softmax at a temperature per question type gives the
probabilities: max(10.9757 - 1.7016 ln n, 0.05) for a choice of n options, 10.732 for yes/no. A request of up to 3,000 tokens is
read twice: the whole user turn written twice, joined by "Read the same input again before answering:" (read once when a
doubled row would not fit the served context). A question whose most likely option has a probability below 0.6 is read once
more with its options in reverse order, and the two distributions are averaged. All rows of one read pass go into one vLLM
generate call, sharing the prefix through the prefix cache. Rows over the served 131,072-token context are declared
unsupported, never cut. No thinking, no abstention.

2B v1.0 and 4B v1.3 (`engine_text.py`): one prompt per question in the state-first layout (the state, the question, its options
labelled (A), (B), ... or the 255 single-token labels, "Answer: ("). When the state and that question are at most 3,500 tokens the
state is read twice (the state, the question with its options, "Read the same input again before answering:", the state again). In
the full-attention layers every prompt token attends to every other; the Gated DeltaNet linear-attention layers stay causal. Two
bands of six layers are run twice with a damped step, x_k = x_(k-1)/2 + G(x_(k-1))/2, on the same masks and positions (the looped-layer
idea of Fastino's GLiDE models). The tied LM head's logits of the option labels at the answer slot go through a softmax at the
temperature of the question's bucket: yes/no and two options, 3 to 10 options, 11 to 255. A question whose most likely option is under
0.8 is read once more with its options reversed, and the two log-probability vectors are averaged. The prompts of a request go
through batched forward passes of at most 65,536 padded tokens. Choice (2 to 255 options) and yes/no questions; a score question is
declared unsupported; a state over 32,768 tokens is cut to that length, as in the other decider-layout engines (no Decision Index
0.3 request reaches it: the longest is under 8,000 tokens). No thinking, no abstention.

## Layout

```
evals/decision_index/engine_vllm.py    the served engine (vLLM, FP8 weights): what made the submitted runs
evals/decision_index/engine_fdm.py     31B v1: FlexDM's reader on vLLM (FP8 weights), adapted from FlexDM (MIT)
evals/decision_index/engine.py         transformers engine, bf16: the v1.2 models (block attention, read twice); reference path for v1.0 / v1.1
evals/decision_index/engine_llama.py   GGUF through llama-server (device parity only; several times slower on this architecture)
evals/decision_index/engine_vl.py      Cerno-VL (image + text): transformers, bf16, bidirectional full-attention layers, 255-way decision head
evals/decision_index/engine_text.py    2B v1.0 / 4B v1.3: transformers, bf16, a prompt per question, read twice, layer loop, reversed re-read
evals/engines.py                       loads the inference wrapper
third_party/decider/                   the inference subset of the open decider package (Apache-2.0): prompt layout, label table, readout, layer loop
sample/                                reference-{27b,9b,4b}.jsonl, reference-{9b,4b}-v1.2.jsonl, reference-27b-v1.1.jsonl, reference-31b-v1.jsonl, reference-4b-v1.3.jsonl and reference-2b-v1.0.jsonl, our answers on the 60 sampled requests
requirements-v1.2.txt                  the v1.2 models' environment (transformers, no vLLM)
requirements-27b-v1.1.txt              the 27B v1.1 environment (vLLM 0.31.0, transformers 5.17.0)
requirements-31b-v1.txt                the 31B v1 environment (vLLM 0.31.0, torch 2.13.0, transformers 5.17.0)
requirements-vl-v1.0.txt               the Cerno-VL environment (the NGC NeMo AutoModel 26.10 container plus the kit with its vision extras)
requirements-text-v1.txt               the 2B v1.0 / 4B v1.3 environment (torch 2.14.1, transformers 5.17.0, flash-linear-attention 0.5.2)
NOTICE.md                              third-party code in this repository, its licences, and the base models
run_sample.sh, compare_runs.py         the two-minute check
examples/                              two example requests, the published answers of the models, a script that re-runs them
```

## Licence and credits

- Code: Apache-2.0 (`LICENSE`). `evals/decision_index/engine_fdm.py` adapts FlexDM's reader (MIT; its copyright and permission
  notice are in the file and in `NOTICE.md`). `third_party/decider/` is the inference subset of decider (Apache-2.0).
- Base models (Apache-2.0): Qwen3.8-27B and Qwen3.5 for the 27B, 9B and 4B models; Gemma 4 31B (`google/gemma-4-31B-it`) for
  the 31B; the post-trained Qwen3.5-4B and Qwen3.5-2B for Cerno 4B v1.3 and 2B v1.0; the post-trained Qwen3.5-4B and Qwen3.5-2B image-text models for
  Cerno-VL 4B and 2B. The Cerno weights are modified versions of their base models; see `NOTICE.md`.
- Read twice follows RE2 (Xu et al. 2023, arXiv 2309.06275), in the layouts of KnowLine Gen5.5 and FlexDM. The layer loop of 4B v1.3
  and 2B v1.0 follows the looped-layer idea of Fastino's GLiDE models (their "Recurrent Looped Transformers" post), re-implemented
  as forward hooks on our own model.
- Not affiliated with TypeSafe AI, Google, Fastino, or the Decision Index maintainers.
