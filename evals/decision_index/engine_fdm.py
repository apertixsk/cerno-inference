"""Decision Index engine for Cerno 31B v1 (Gemma 4 31B, causal attention, FP8 weights): FlexDM's reader on vLLM.

    python -m decision_index run --edition 0.3 --engine evals.decision_index.engine_fdm:FlexDMEngine --option model=apertixai/cerno-31b-v1

The reader is adapted from FlexDM's reader.py and vllm_reader.py (github.com/1000luca/FlexDM, tag v1.0; MIT, licence below and in
NOTICE.md). Per request:
  - layout "header": the chat template's head, the list of the request's question texts ("Questions that will be asked about the
    context:"), "Context:" and the state; then one row per question: the question and its labelled options ("(A) ..." for up to 10
    options, otherwise one single-token label each, up to 255), the template's tail with thinking off, and "Answer: (": the next
    token is the option label. Layout "decider" is the same without the question list;
  - read twice: a request of at most `twice_max_tokens` tokens read once (the context and all its question rows) is written twice,
    the second copy after "Read the same input again before answering:", when every doubled row fits the served context; otherwise
    it is read once;
  - readout: one vLLM step per row, the log-probabilities of the option labels after Gemma's final logit soft cap (vLLM
    `logprobs_mode: raw_logprobs`, `logprob_token_ids`), then a softmax of log-probability / T, with T per question type: choice
    max(temperature_choice + temperature_choice_log_slope * ln(options), 0.05), yes/no temperature_noul (noul_bias added to "yes");
  - reverse_below: a question whose most likely option has a probability below it is read once more with its options in reverse
    order, and the two distributions are averaged;
  - all rows of one read pass go into one generate call, the shared prefix served from vLLM's prefix cache.
Rows longer than the served context are declared unsupported, never cut; so are score questions and choices with more than 255
options.

Settings: the model's decider_config.json (local folder or Hub id, `reader: flexdm`), then `--option key=value` for any of them.
Options that are not reader settings go to vLLM's LLM(...) over the config's `vllm` block (e.g. max_model_len,
gpu_memory_utilization, quantization). Nothing is defaulted here: a setting missing from both stops the engine.

MIT licence of the adapted code (FlexDM, github.com/1000luca/FlexDM, LICENSE):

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
"""
import hashlib
import json
import math
import os
import string
import time

from decision_index.engines.base import Engine, Unsupported

# reader settings read from decider_config.json (or an --option); every other option is a vLLM setting
SETTINGS = ("layout", "read_twice", "twice_max_tokens", "reverse_below", "temperature_choice", "temperature_choice_log_slope",
            "temperature_noul", "noul_bias", "deep_gemm")
LAYOUTS = ("decider", "header")
LETTERS = "ABCDEFGHIJ"
MAX_OPTIONS = 255
ANNOTATE_MIN = 8
NOUL_WITHOUT_INSTRUCTIONS = "Which answer fits the context?"
READ_AGAIN = "\n\nRead the same input again before answering:\n"
QUESTIONS_HEAD = "Questions that will be asked about the context:\n"
QUESTIONS_ITEM = "- "
SENTINEL = "@@CERNO_USER_CONTENT@@"     # splits the rendered chat template into head and tail; never part of a prompt
THINKING_BLOCKS = (("<think>\n", "</think>\n\n"), ("<think>", "</think>\n\n"), ("<|channel>thought\n", "<channel|>"))
ANSWER = "Answer: ("
OPEN = "\n("
MIN_TEMPERATURE = 0.05
MAX_LABEL_IDS = 128                    # vLLM's limit on logprob_token_ids per request
LENGTH_MARKERS = ("maximum model length", "maximum context length", "longer than the maximum")


def flag(v):
    """Switches arrive as booleans or strings."""
    return v.strip().lower() in ("1", "true", "yes", "on") if isinstance(v, str) else bool(v)


def _txt(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def annotate_indices(x, min_len=ANNOTATE_MIN):
    """Each element's position written into arrays of 8 or more elements (dicts get "_index" first, other values become
    {"_index": i, "value": v}), recursively."""
    if isinstance(x, list):
        if len(x) >= min_len:
            return [{"_index": i, **annotate_indices(v, min_len)} if isinstance(v, dict) else {"_index": i, "value": annotate_indices(v, min_len)}
                    for i, v in enumerate(x)]
        return [annotate_indices(v, min_len) for v in x]
    if isinstance(x, dict):
        return {k: annotate_indices(v, min_len) for k, v in x.items()}
    return x


def render_state(state):
    """Strings verbatim, anything else as JSON after annotate_indices."""
    return state if isinstance(state, str) else json.dumps(annotate_indices(state), ensure_ascii=False)


def render_question(q):
    """-> (question text, option texts, option keys). Choice: 2..255 options, "key" or "key: description"; yes/no: options
    no / yes keyed [False, True]. Other question types are unsupported."""
    kind, crit, raw = q["type"], q.get("criteria"), q.get("instructions", "")
    if kind == "choice":
        if isinstance(crit, (list, tuple)):
            crit = {str(c): None for c in crit}
        if not isinstance(crit, dict) or not 2 <= len(crit) <= MAX_OPTIONS:
            raise Unsupported(f"options per choice: a map of 2..{MAX_OPTIONS} options is required")
        keys = list(crit)
        return _txt(raw), [k if crit[k] in (None, "") else f"{k}: {_txt(crit[k])}" for k in keys], keys
    if kind == "noul":
        crit = crit if isinstance(crit, dict) else {}
        no, yes = crit.get("false", crit.get(False)), crit.get("true", crit.get(True))
        text = NOUL_WITHOUT_INSTRUCTIONS if raw in (None, "") else _txt(raw)
        return text, ["no" if no in (None, "") else f"no: {_txt(no)}", "yes" if yes in (None, "") else f"yes: {_txt(yes)}"], [False, True]
    raise Unsupported("Unsupported question type " + str(kind))


class Layout:
    """Token ids of the prompt rows; parts are encoded separately and their ids concatenated. Needs only the tokenizer. Raises
    ValueError if the template has no head/tail split, the labels are not 255 distinct single tokens, a label A..J is not one
    token after "Answer: (", or the template's tail merges with the answer slot."""

    def __init__(self, tok):
        if not getattr(tok, "chat_template", None):
            raise ValueError("the tokenizer has no chat template")
        self.tok = tok
        kw = {"enable_thinking": False} if "enable_thinking" in tok.chat_template else {}
        head, tail = tok.apply_chat_template([{"role": "user", "content": SENTINEL}], tokenize=False, add_generation_prompt=True, **kw).split(SENTINEL)
        for opened, closed in THINKING_BLOCKS:
            if tail.endswith(opened):
                tail += closed
        self.head_text, self.tail_text = head, tail
        self.head, self.tail = self.enc(head), self.enc(tail)
        self.answer = self.enc(ANSWER)
        self.open = self.enc(OPEN)
        names = list(string.ascii_uppercase) + [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]
        single = [(n, t[0]) for n, t in ((n, self.enc(n)) for n in names) if len(t) == 1][:MAX_OPTIONS]
        self.labels, self.label_ids = [n for n, _ in single], [i for _, i in single]
        if len(self.label_ids) != MAX_OPTIONS or len(set(self.label_ids)) != MAX_OPTIONS:
            raise ValueError("the tokenizer does not have 255 distinct single-token labels")
        for n, i in single[: len(LETTERS)]:
            if self.enc(ANSWER + n) != self.answer + [i]:
                raise ValueError(f"the label {n!r} is not one token after 'Answer: ('")
        if self.enc(tail + ANSWER) != self.tail + self.answer:
            raise ValueError("the chat template tail merges with the answer slot")

    def enc(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    @staticmethod
    def listing(texts):
        """The header layout's list of every question of the request, placed before the state."""
        return QUESTIONS_HEAD + "\n".join(QUESTIONS_ITEM + t for t in texts) + "\n\n"

    def context(self, state, texts=None):
        """Ids up to the end of the state; with `texts`, the header layout (list and state encoded apart)."""
        ids = self.head + (self.enc(self.listing(texts)) if texts is not None else [])
        return ids + self.enc("Context:\n" + render_state(state))

    def again(self, state, texts=None):
        """Ids that start the second copy of the user turn, up to the end of its state (one string)."""
        return self.enc(READ_AGAIN + (self.listing(texts) if texts is not None else "") + "Context:\n" + render_state(state))

    def block(self, text, options):
        """The question and its labelled options: up to 10 options as one string "\\n(A) o..."; above that "\\n(" + the option's
        single-token label id + ") o" per option."""
        ids = self.enc(f"\n\nQuestion: {text}\nOptions:")
        if len(options) <= len(LETTERS):
            ids += self.enc("".join(f"\n({LETTERS[j]}) {o}" for j, o in enumerate(options)))
        else:
            for j, o in enumerate(options):
                ids += self.open + [self.label_ids[j]] + self.enc(f") {o}")
        return ids

    def question(self, text, options, again=None):
        """Ids after the context: the block, [the second copy + the block again], the template's tail, the answer slot."""
        ids = self.block(text, options)
        if again:
            ids = ids + again + ids
        return ids + self.tail + self.answer


def read_twice_decision(ctx_len, once_lens, twice_lens, read_twice, twice_max_tokens, limit):
    """-> (whole, fits, once_tokens). A request is written twice when read_twice is on, every row written twice fits the token
    limit, and the request read once (context + all its question rows) has at most twice_max_tokens tokens (<= 0: no cap)."""
    fits = [twice_lens is not None and ctx_len + n <= limit for n in (twice_lens or [None] * len(once_lens))]
    once_tokens = ctx_len + sum(once_lens)
    whole = bool(read_twice) and all(fits) and (twice_max_tokens <= 0 or once_tokens <= twice_max_tokens)
    return whole, fits, once_tokens


def check_limit(ctx, piece, limit):
    """Rows above the token limit are refused, never cut."""
    if len(ctx) + len(piece) > limit:
        raise Unsupported(f"maximum context length: a row of {len(ctx) + len(piece)} tokens exceeds the declared limit of {limit}")


def render_request(lay, state, questions, header, read_twice, twice_max_tokens, limit):
    """Every question rendered, the context (with the question list when `header`), the second copy when read_twice, both rows
    of every question, the request's read-twice decision and the rows of the first read."""
    rendered = [(key, q["type"], *render_question(q)) for key, q in questions.items()]
    texts = [text for _, _, text, _, _ in rendered] if header else None
    ctx = lay.context(state, texts)
    again = lay.again(state, texts) if read_twice else None
    once = [lay.question(text, options) for _, _, text, options, _ in rendered]
    twice = [lay.question(text, options, again) if again else None for _, _, text, options, _ in rendered]
    whole, fits, once_tokens = read_twice_decision(len(ctx), [len(x) for x in once], [len(x) for x in twice] if again else None,
                                                   read_twice, twice_max_tokens, limit)
    first = [t if whole else o for o, t in zip(once, twice)]
    for piece in first:
        check_limit(ctx, piece, limit)
    return {"rendered": rendered, "ctx": ctx, "again": again, "whole": whole, "once_tokens": once_tokens, "first": first,
            "ns": [len(keys) for *_, keys in rendered], "kinds": [kind for _, kind, *_ in rendered]}


def softmax(scores):
    top = max(scores)
    weights = [math.exp(x - top) for x in scores]
    total = sum(weights)
    return [w / total for w in weights]


def temperature(kind, n, s):
    """-> (T, yes bias): choice T = max(temperature_choice + temperature_choice_log_slope * ln(n), 0.05); yes/no T =
    temperature_noul with noul_bias."""
    if kind == "noul":
        return float(s["temperature_noul"]), float(s["noul_bias"])
    return max(float(s["temperature_choice"]) + float(s["temperature_choice_log_slope"]) * math.log(n), MIN_TEMPERATURE), 0.0


def probs(scores, kind, s, reverse=False):
    """Softmax over the shown options of label log-probability / T; the yes bias goes to "yes" (position 1, or 0 when the
    options are shown reversed)."""
    t, bias = temperature(kind, len(scores), s)
    x = [v / t for v in scores]
    if bias:
        x[0 if reverse else 1] += bias
    return softmax(x)


class VllmBackend:
    """Log-probabilities of given token ids at the position after each prompt, from one vLLM decoding step."""

    def __init__(self, **llm_kwargs):
        from vllm import LLM, SamplingParams
        self.llm, self.SamplingParams = LLM(**llm_kwargs), SamplingParams

    def max_model_len(self):
        return int(self.llm.llm_engine.model_config.max_model_len)

    def read(self, prompts, label_ids):
        """-> (one list of log-probabilities per prompt, in the order of its label ids; prompt tokens served from the prefix
        cache per prompt). Label ids go in chunks of 128; each chunk is sent with the prompts that read one."""
        found = [{} for _ in prompts]
        cached = [None] * len(prompts)
        width = max(map(len, label_ids), default=0)
        for start in range(0, width, MAX_LABEL_IDS):
            rows = [k for k, ids in enumerate(label_ids) if len(ids) > start]
            params = [self.SamplingParams(max_tokens=1, temperature=0.0, logprob_token_ids=label_ids[k][start:start + MAX_LABEL_IDS], detokenize=False)
                      for k in rows]
            outs = self.llm.generate([{"prompt_token_ids": prompts[k]} for k in rows], params, use_tqdm=False)
            if len(outs) != len(rows):
                raise RuntimeError(f"vLLM returned {len(outs)} outputs for {len(rows)} prompts")
            for k, o in zip(rows, outs):
                got = o.prompt_token_ids if isinstance(o.prompt_token_ids, list) else list(o.prompt_token_ids)
                if got != prompts[k]:
                    raise RuntimeError("vLLM read other token ids than the ones sent (order or added tokens)")
                step = o.outputs[0].logprobs[0]
                for t in label_ids[k][start:start + MAX_LABEL_IDS]:
                    found[k][t] = float(step[t].logprob)
                if cached[k] is None:
                    cached[k] = int(o.num_cached_tokens or 0)
        return [[found[k][t] for t in ids] for k, ids in enumerate(label_ids)], cached

    def close(self):
        core = getattr(getattr(self.llm, "llm_engine", None), "engine_core", None)
        if core is not None and hasattr(core, "shutdown"):
            core.shutdown()


class FlexDMReader:
    """The read policy of one request over any backend with read(prompts, label_ids) -> (scores, cached): the first read of every
    row in one call, then the reversed read of the unsure questions in a second call."""

    def __init__(self, lay, backend, settings, limit):
        if settings["layout"] not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, not {settings['layout']!r}")
        self.lay, self.backend, self.limit = lay, backend, int(limit)
        self.header = settings["layout"] == "header"
        self.read_twice, self.twice_max_tokens = flag(settings["read_twice"]), int(settings["twice_max_tokens"])
        self.reverse_below = float(settings["reverse_below"])
        self.temps = {k: float(settings[k]) for k in ("temperature_choice", "temperature_choice_log_slope", "temperature_noul", "noul_bias")}

    def _read(self, ctx, pieces, ns):
        if not pieces:
            return [], []
        try:
            return self.backend.read([ctx + piece for piece in pieces], [self.lay.label_ids[:n] for n in ns])
        except ValueError as exc:
            if not any(m in str(exc) for m in LENGTH_MARKERS):
                raise
            raise Unsupported(f"maximum context length: {exc}") from exc

    def __call__(self, state, questions):
        """-> (answers in the caller's option order, raw readout per question)."""
        P = render_request(self.lay, state, questions, self.header, self.read_twice, self.twice_max_tokens, self.limit)
        scores, cached = self._read(P["ctx"], P["first"], P["ns"])
        pr = [probs(sc, kind, self.temps) for sc, kind in zip(scores, P["kinds"])]
        flipped = {}
        if self.reverse_below > 0:
            low = [i for i, p in enumerate(pr) if max(p) < self.reverse_below]
            rev = [self.lay.question(P["rendered"][i][2], P["rendered"][i][3][::-1], P["again"] if P["whole"] else None) for i in low]
            for piece in rev:
                check_limit(P["ctx"], piece, self.limit)
            back_scores, _ = self._read(P["ctx"], rev, [P["ns"][i] for i in low])
            for i, sc in zip(low, back_scores):
                back = probs(sc, P["kinds"][i], self.temps, reverse=True)[::-1]    # reversed positions back to the caller's order
                flipped[i] = sc
                pr[i] = [(a + b) / 2 for a, b in zip(pr[i], back)]
        answers, raw = {}, {}
        for i, (key, kind, _, _, keys) in enumerate(P["rendered"]):
            raw[key] = {"label_logprobs": [round(x, 6) for x in scores[i]], "prompt_tokens": len(P["ctx"]) + len(P["first"][i]),
                        "cached_prefix_tokens": cached[i], "read_twice": P["whole"]}
            if i in flipped:
                raw[key]["reversed_label_logprobs"] = [round(x, 6) for x in flipped[i]]
            if kind == "noul":
                answers[key] = {"type": "noul", "noul": pr[i][1]}
            else:
                answers[key] = {"type": "choice", "choice": keys[max(range(len(keys)), key=pr[i].__getitem__)], "probabilities": dict(zip(keys, pr[i]))}
        return answers, raw


def _model_file(model, name, revision=None):
    """A file of a checkpoint (local folder or Hub id) -> its local path."""
    p = os.path.join(model, name)
    if os.path.isdir(model):
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(model, name, revision=revision)


def stored_quantization(config_path):
    """What the weights are, from the checkpoint's config.json: the compressed-tensors FP8 export reports itself."""
    try:
        q = json.load(open(config_path)).get("quantization_config") or {}
    except (OSError, ValueError):
        return "unknown (config.json unreadable)"
    if not q:
        return "bf16 (as stored)"
    groups = q.get("config_groups") or {}
    g = next(iter(groups.values()), {}) if isinstance(groups, dict) else {}
    w, a = g.get("weights") or {}, g.get("input_activations") or {}
    bits = f"W{w.get('num_bits', '?')}A{a.get('num_bits', '?')}" if w else ""
    return f"{q.get('quant_method', 'quantized')} {q.get('format') or ''} {bits} (as stored)".replace("  ", " ").strip()


class FlexDMEngine(Engine):
    name = "cerno_fdm"
    question_types = ("choice", "noul")
    latency = ("In-process request wall time including prompt construction: one vLLM generate call per read pass of a request "
               "(all its rows together, the shared prefix from vLLM's prefix cache); excludes model loading.")

    def __init__(self, model=None, revision=None, stand_in_backend=None, stand_in_tokenizer=None, **options):
        """stand_in_backend / stand_in_tokenizer: objects with the same interface for CPU checks; otherwise vLLM and the model's
        own tokenizer."""
        super().__init__(model=model, revision=revision, **options)
        if not model:
            raise ValueError("FlexDMEngine needs --option model=<checkpoint dir or Hub id>")
        t0 = time.time()
        dpath = _model_file(model, "decider_config.json", revision)
        raw = open(dpath, "rb").read()
        cfg = json.loads(raw)
        if cfg.get("reader") != "flexdm":
            raise ValueError(f"{model}: decider_config.json declares reader {cfg.get('reader')!r}; this engine serves checkpoints "
                             "with reader 'flexdm' (use evals.decision_index.engine.engine_for to pick the engine)")
        if cfg.get("attention", "causal") != "causal":
            raise ValueError(f"{model} uses {cfg.get('attention')} attention, which vLLM cannot apply")
        missing = [k for k in SETTINGS if k not in cfg and k not in options] + ([] if isinstance(cfg.get("vllm"), dict) else ["vllm"])
        if missing:
            raise ValueError(f"{model}: settings {missing} are in neither decider_config.json nor the options")
        settings = {k: options.pop(k) if k in options else cfg[k] for k in SETTINGS}
        vkw = dict(cfg["vllm"])
        vkw.update(options)                     # every other option is a vLLM setting (vLLM refuses unknown names)
        for k, off in (("quantization", ("", "none", "null", "bf16", "bfloat16")), ("attention_backend", ("", "auto", "none", "null"))):
            if isinstance(vkw.get(k), str) and vkw[k].strip().lower() in off:
                vkw[k] = None
        tokenizer = stand_in_tokenizer
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.lay = Layout(tokenizer)
        backend = stand_in_backend
        if backend is None:
            if not flag(settings["deep_gemm"]):
                os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")   # block FP8 on sm_120 picks DeepGEMM, which fails there
            backend = VllmBackend(model=model, tokenizer=model, revision=revision, tokenizer_revision=revision, **vkw)
            mml = backend.max_model_len()
        else:
            mml = int(vkw["max_model_len"])
        self.backend, self.limit = backend, mml - 1           # one position is the answer slot
        self.reader = FlexDMReader(self.lay, backend, settings, self.limit)
        self.settings, self.vllm_options = settings, vkw
        self.model_path = model
        tag = model.rstrip("/")
        self.tag = os.path.basename(os.path.dirname(tag)) if tag.endswith("/model") else os.path.basename(tag)
        try:
            self.quantization = stored_quantization(_model_file(model, "config.json", revision))
        except Exception:  # noqa: BLE001  (reporting only)
            self.quantization = "unknown"
        if vkw.get("quantization"):
            self.quantization = f"{vkw['quantization']} (applied by vLLM at load)"
        s = settings
        self.provenance = {
            "kind": "local-weights-vllm", "reader": "FlexDM's reader (github.com/1000luca/FlexDM, MIT), adapted",
            "model_path": model, "revision": revision, "quantization": self.quantization,
            "decider_config_sha256": hashlib.sha256(raw).hexdigest(), "settings": s,
            "vllm_options": vkw, "VLLM_USE_DEEP_GEMM": os.environ.get("VLLM_USE_DEEP_GEMM"), "max_row_tokens": self.limit,
            "label_ids_head": self.lay.label_ids[:12], "loaded_seconds": round(time.time() - t0),
            "policy": ("The state is preceded by the list of every question of the request ('Questions that will be asked about the "
                       "context:'). " if s["layout"] == "header" else "")
                      + "One row per question in the model's chat template with thinking off, ending at 'Answer: ('; vLLM reads one step "
                      "and returns the log-probabilities (after the final soft cap) of the option labels, which go through a softmax at a "
                      "temperature per question type. Options keep the request's order. Rows above the token limit are refused, never cut."
                      + (" The user turn is written twice, joined by 'Read the same input again before answering:'"
                         + (f", in requests of at most {int(s['twice_max_tokens'])} tokens (read once)" if int(s["twice_max_tokens"]) > 0 else "")
                         + " when every doubled row fits the served context." if flag(s["read_twice"]) else "")
                      + (f" A question whose most likely option has probability below {float(s['reverse_below'])} is read once more with "
                         "its options in reverse order, and the two distributions are averaged." if float(s["reverse_below"]) > 0 else ""),
        }

    def runtime(self):
        info = {"quantization": self.quantization}
        try:
            import torch
            import vllm
            info.update(device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", vllm=vllm.__version__,
                        torch=torch.__version__, cuda=torch.version.cuda)
        except Exception as exc:  # noqa: BLE001  (a CPU check's stand-in backend has no vLLM)
            info["note"] = f"runtime details unavailable: {type(exc).__name__}"
        try:
            import transformers
            info["transformers"] = transformers.__version__
        except ImportError:
            pass
        return info

    def close(self):
        if hasattr(self.backend, "close"):
            self.backend.close()

    def __call__(self, state, questions):
        answers, raw = self.reader(state, questions)
        return {"model": self.tag, "answers": answers, "usage": {"input_tokens": sum(v["prompt_tokens"] for v in raw.values())}}, raw
