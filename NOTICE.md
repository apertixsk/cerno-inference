# Notices

This repository is Apache-2.0 (`LICENSE`), except for the third-party parts listed here under their own terms.

## FlexDM's reader (MIT): `evals/decision_index/engine_fdm.py`

Cerno 31B v1 is read with FlexDM's Decision Index reader, adapted from `reader.py` and `vllm_reader.py` of FlexDM
(https://github.com/1000luca/FlexDM, tag v1.0; sha256 9ee4dbf4... and d69770c5...). The parts taken over:
- the prompt layout: the question list before the state, "Context:", one row per question with its labelled options, the chat
  template's tail with thinking off and "Answer: ("; the 255 single-token labels and their checks; the `_index` annotation of
  long arrays in JSON states;
- the read policy: read twice for requests of up to `twice_max_tokens` tokens, the reversed re-read of questions whose top
  probability is below `reverse_below` with the two distributions averaged, rows above the context refused rather than cut;
- the readout: label log-probabilities from one vLLM step (`logprob_token_ids`, in chunks of 128), a softmax at a temperature per
  question type.

Changes: only the read path Cerno 31B v1 uses is kept (no re-read of uncertain questions written twice, no `options` temperature
scheme, no system turn, no LoRA serving); every setting comes from the model's `decider_config.json` or an engine option; the
kit's `Unsupported` is raised directly; the template sentinel is renamed. The settings Cerno 31B v1 ships (header layout, read
twice up to 3,000 tokens, `reverse_below` 0.6, temperatures 10.9757 / -1.7016 per ln(options) for choices and 10.732 for yes/no)
are those of the FlexDM-LoRA v2.1 Decision Index run.

```
MIT License

Copyright (c) 2026 1000luca

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## decider (Apache-2.0): `third_party/decider/`

The inference subset of decider; source, licence and local changes in `third_party/decider/NOTICE.md` and `LOCAL_CHANGES.md`.

## Base models of the Cerno weights (Apache-2.0)

The Cerno models are modified (fine-tuned) versions of their base models, which are Apache-2.0:
- Cerno 31B v1: Gemma 4 31B, `google/gemma-4-31B-it` (https://huggingface.co/google/gemma-4-31B-it; licence
  https://ai.google.dev/gemma/docs/gemma_4_license, the Apache License 2.0), by Google DeepMind;
- Cerno 27B v1.0 and v1.1: `Qwen/Qwen3.8-27B`; Cerno 9B and 4B: Qwen3.5-9B / Qwen3.5-4B (v1.2: the post-trained models, v1.0 and
  v1.1: the base models);
- Cerno 4B v1.3 and 2B v1.0: `Qwen/Qwen3.5-4B` / `Qwen/Qwen3.5-2B`, the post-trained models;
- Cerno-VL 4B v1.0 and 2B v1.0: `Qwen/Qwen3.5-4B` / `Qwen/Qwen3.5-2B`, the post-trained image-text models (language model and
  vision encoder).

The weights are distributed on the Hugging Face Hub (`apertixai/cerno-*`), not in this repository. Cerno is not affiliated with
or endorsed by Google, Qwen, TypeSafe AI or the Decision Index maintainers.

## The Decision Index kit (MIT)

Installed by the requirements files (https://github.com/apolinario/decision-index at 9eb2dbe); not vendored here. Its benchmark
data stays under each dataset's own terms and is never shipped in this repository.
