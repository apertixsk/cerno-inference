"""Cerno text engine (transformers, bf16): Cerno 2B v1.0 and Cerno 4B v1.3.

    python -m decision_index run --edition 0.3 --engine evals.decision_index.engine_text:CernoTextEngine \
        --option model=<checkpoint dir or Hub id> [--option revision=<commit>] --out <dir> [--rows <shard>]

One request = a state and its typed questions (`choice` with 2 to 255 options, `noul` yes/no). Every question is read in its own
prompt, in the decider layout (the state first, then the question with its options labelled (A), (B), ... and "Answer: ("), and the
prompts of a request are batched into forward passes of at most `batch_tokens` padded tokens. Per question:
- read twice: when the state and that one question are at most `read_twice_tokens` tokens (3,500), the state is the original state,
  the question with its options, "Read the same input again before answering:" and the state again (after RE2, Xu et al. 2023, in
  the layout of KnowLine Gen5.5 and FlexDM);
- attention (`bidir`): every prompt token attends to every other in the full-attention layers; the Gated DeltaNet linear-attention
  layers stay causal;
- a layer loop (`layer_loop`, decider/layer_loop.py): two bands of six layers are run twice, damped (2B "8-13,14-19:2", 4B
  "12-17,18-23:2");
- readout: the tied LM head's logits of the option-label tokens at "Answer: (", a softmax at the temperature of the question's bucket
  (`temp_bin` for yes/no and 2 options, `temp_mc` for 3 to 10, `temp_wide` for 11 to 255);
- option-order averaging (`perm_tta` 2, `perm_tta_thresh` 0.8): a question whose most likely option has a probability below 0.8 is read
  once more with its options in reverse order, and the two log-probability vectors are averaged (a renormalised geometric mean).
No generation, no abstention. A state longer than `max_state_tokens` (32,768) is cut at that length, as in the other decider-layout
engines; a prompt that does not fit in memory alone is declared unsupported.

Settings come from the checkpoint's `decider_config.json` (local directory, or the Hub through `hf_hub_download`); engine options
override them: read_twice_tokens, layer_loop, perm_tta, perm_tta_thresh, temp_bin, temp_mc, temp_wide, batch_tokens,
max_state_tokens, revision."""
import json, math, os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (ROOT, os.path.join(ROOT, "third_party", "decider"), os.path.join(ROOT, "third_party", "decision-index")):
    if p not in sys.path: sys.path.insert(0, p)
from decision_index.engines.base import Engine, Unsupported


def text_config(model, revision=None):
    """The checkpoint's decider_config.json (local directory or Hub id), or {} when it has none."""
    try:
        if os.path.isdir(model):
            p = os.path.join(model, "decider_config.json")
        else:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download(model, "decider_config.json", revision=revision)
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


class CernoTextEngine(Engine):
    name = "cerno-text"
    question_types = ("choice", "noul")
    latency = ("Device-synchronized in-process request wall time: one prompt per question (read twice when short), batched forward "
               "passes with the layer loop, option-label readout, a second option order for uncertain questions; excludes model loading.")

    def __init__(self, model=None, revision=None, temperature=None, max_state_tokens=32768, read_twice_tokens=None, unpack_questions=None,
                 layer_loop=None, perm_tta=None, perm_tta_thresh=None, batch_tokens=65536, temp_bin=None, temp_mc=None, temp_wide=None, **options):
        super().__init__(**options)
        if not model:
            raise ValueError("CernoTextEngine needs --option model=<checkpoint dir or Hub id>")
        cfg = text_config(model, revision)
        if cfg.get("reader") not in (None, "cerno-text"):
            raise ValueError(f"{model} declares the {cfg.get('reader')!r} reader; CernoTextEngine reads cerno-text checkpoints "
                             "(use evals.decision_index.engine.engine_for to pick the engine)")
        if str(cfg.get("prompt_format", "decider")) not in ("decider", "legacy", ""):
            raise ValueError(f"prompt_format {cfg.get('prompt_format')!r} is not the decider layout this engine renders")
        if cfg.get("readout_head"):
            raise ValueError("this checkpoint declares an untied readout head; CernoTextEngine reads the tied LM head only")
        pick = lambda opt, key, default: opt if opt is not None else cfg.get(key, default)
        self.read_twice_tokens = int(pick(read_twice_tokens, "read_twice_tokens", 0))
        self.unpack_questions = int(pick(unpack_questions, "unpack_questions", 1))
        if self.unpack_questions != 1:
            raise ValueError("CernoTextEngine reads one question per prompt (unpack_questions=1); packed prompts are CernoEngine's")
        self.layer_loop_spec = pick(layer_loop, "layer_loop", None) or None
        self.perm_tta = max(1, int(pick(perm_tta, "perm_tta", 1)))
        self.perm_tta_thresh = float(pick(perm_tta_thresh, "perm_tta_thresh", 0.0))
        self.batch_tokens = max(1024, int(batch_tokens))
        self.max_state_tokens = int(max_state_tokens)
        self.temp_bin, self.temp_mc, self.temp_wide = (None if v is None else float(v) for v in
                                                       (pick(temp_bin, "temp_bin", None), pick(temp_mc, "temp_mc", None), pick(temp_wide, "temp_wide", None)))
        import torch
        from decider.infer import Decider
        self.torch = torch
        hub_id = None
        if revision:   # a Hub id pinned to one commit: weights, tokenizer and decider_config.json all come from that snapshot
            from huggingface_hub import snapshot_download
            hub_id, model = model, snapshot_download(model, revision=revision)
        self.model_path = model
        self.d = Decider(model, temperature=float(temperature) if temperature is not None else None, layer_loop=self.layer_loop_spec)
        if self.d.attention not in ("bidir", "block", "causal"):
            raise ValueError(f"attention {self.d.attention!r} is not supported")
        self.tag = hub_id.split("/")[-1] if hub_id else os.path.basename(model.rstrip("/"))
        temps = {k: v for k, v in (("temp_bin", self.temp_bin), ("temp_mc", self.temp_mc), ("temp_wide", self.temp_wide)) if v is not None}
        self.provenance = {
            "kind": "local-weights" if not hub_id and os.path.isdir(model) else "hub-weights", "model_path": hub_id or model, "revision": revision,
            "engine": "evals/decision_index/engine_text.py:CernoTextEngine", "reader": "cerno-text", "dtype": "bf16",
            "attention": self.d.attention, "prompt_format": "decider", "read_twice_tokens": self.read_twice_tokens,
            "unpack_questions": self.unpack_questions, "layer_loop": self.d.layer_loop.describe() if self.d.layer_loop else None,
            "perm_tta": self.perm_tta, "perm_tta_thresh": self.perm_tta_thresh, "temperatures": temps, "default_temperature": self.d.T,
            "batch_tokens": self.batch_tokens, "max_state_tokens": self.max_state_tokens,
            "policy": ("one prompt per question in the decider layout (state first, options labelled (A).. or the 255 single-token labels, "
                       "'Answer: ('), read twice when the state and the question are at most read_twice_tokens tokens; prompts batched up to "
                       "batch_tokens padded tokens; full-attention layers bidirectional over the prompt, linear-attention layers causal; "
                       "the layer loop; tied LM-head logits of the option labels, softmax at the bucket temperature; a question under "
                       "perm_tta_thresh read again with its options reversed and the log-probabilities averaged; choice (2-255 options) "
                       "and noul only; no abstention")}

    # ---- temperatures ----
    def _item_temp(self, qspec, options):
        """The readout temperature of one question: yes/no and 2 options -> temp_bin, 3-10 -> temp_mc, 11+ -> temp_wide."""
        qt = qspec.get("type")
        if qt == "noul":
            if self.temp_bin is not None:
                return float(self.temp_bin)
        elif qt == "choice":
            if len(options) > 10:
                for v in (self.temp_wide, self.temp_mc):
                    if v is not None:
                        return float(v)
            elif len(options) == 2:
                if self.temp_bin is not None:
                    return float(self.temp_bin)
            elif self.temp_mc is not None:
                return float(self.temp_mc)
        return float(self.d.T)

    # ---- option orders and their pooling ----
    @staticmethod
    def _option_perms(n, k_tta):
        """k_tta=1 -> [identity]; k_tta=2 -> [identity, reversed]; k_tta>2 adds distinct cyclic shifts."""
        if k_tta <= 1 or n <= 1:
            return [list(range(n))]
        perms = [list(range(n)), list(range(n - 1, -1, -1))]
        if k_tta > 2 and n > 2:
            seen = {tuple(p) for p in perms}
            for step in range(1, n):
                cand = [(i + step) % n for i in range(n)]
                if tuple(cand) not in seen:
                    perms.append(cand); seen.add(tuple(cand))
                if len(perms) >= k_tta:
                    break
        return perms[:k_tta]

    @staticmethod
    def _permute_qspec(qspec, perm):
        if qspec.get("type") != "choice":
            return qspec
        crit = qspec.get("criteria")
        if isinstance(crit, dict):
            keys = list(crit)
            new_crit = {keys[i]: crit[keys[i]] for i in perm}
        elif isinstance(crit, (list, tuple)):
            new_crit = [crit[i] for i in perm]
        else:
            return qspec
        out = dict(qspec); out["criteria"] = new_crit
        return out

    @staticmethod
    def _pool_log_probs(canon_log_probs, n):
        """Average the un-permuted log-probability vectors (a geometric mean, renormalised)."""
        valid = []
        for lp in canon_log_probs:
            if len(lp) != n:
                continue
            vals = [float(x) for x in lp]
            if any(not math.isfinite(x) for x in vals):
                continue
            valid.append(vals)
        if not valid:
            return [1.0 / n] * n
        m = len(valid)
        log_avg = [sum(lp[i] for lp in valid) / m for i in range(n)]
        mx = max(log_avg)
        exps = [math.exp(v - mx) for v in log_avg]
        s = sum(exps) or 1.0
        return [v / s for v in exps]

    # ---- requests ----
    def __call__(self, state, questions):
        qs = {}
        for k, q in questions.items():
            t = q.get("type")
            if t == "choice":
                n = len(q.get("criteria") or {})
                if n < 2: raise Unsupported("a choice needs at least two options")
                if n > 255: raise Unsupported(f"choice with {n} options per choice exceeds the 255 the readout supports")
            elif t != "noul":
                raise Unsupported("Unsupported question type " + str(t))
            qs[k] = {kk: q[kk] for kk in ("type", "instructions", "criteria") if kk in q}
        out = self._run(state, qs)
        answers = {}; self.degenerate = getattr(self, "degenerate", 0)
        for k, a in out["answers"].items():
            if a["type"] == "choice":
                p = {kk: float(v) for kk, v in a["probabilities"].items()}
                keys = list(qs[k]["criteria"]); s_ = sum(v for v in p.values() if v == v)
                if any(kk not in p or not (p[kk] == p[kk]) for kk in keys) or not (0.99 <= s_ <= 1.01):
                    self.degenerate += 1; p = {kk: 1.0 / len(keys) for kk in keys}   # a non-finite slot: uniform rather than lose the request
                answers[k] = {"type": "choice", "choice": max(p, key=p.get), "probabilities": p}
            else:
                v = float(a["noul"]); answers[k] = {"type": "noul", "noul": v if v == v else 0.5}
        return {"model": self.tag, "answers": answers}, out

    @staticmethod
    def _read_twice_single(state, qspec):
        """Read twice, one question: the state, that question with its options, "Read the same input again before answering:", the state."""
        st = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        ins_raw = qspec.get("instructions", "")
        ins = ins_raw if isinstance(ins_raw, str) else json.dumps(ins_raw, ensure_ascii=False)
        if qspec.get("type") == "choice":
            c = qspec.get("criteria") or {}
            opts = "; ".join(
                f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}" if v not in (None, "") and v != k else str(k)
                for k, v in (c.items() if isinstance(c, dict) else ((x, "") for x in c)))
            line = f"- {ins} Options: {opts}"
        else:
            line = f"- {ins} (yes or no)"
        return f"{st}\n\nQuestions:\n{line}\n\nRead the same input again before answering:\n\n{st}"

    def _tok(self):
        if getattr(self, "_tokenizer", None) is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        return self._tokenizer

    def _est_tokens(self, state, qs):
        txt = json.dumps(state, ensure_ascii=False) + json.dumps(qs, ensure_ascii=False)
        if len(txt) < 24000: return len(txt) / 3.5          # cannot exceed ~7k tokens: skip the tokenizer
        return len(self._tok()(txt, add_special_tokens=False)["input_ids"]) * 1.08   # the rendered prompt adds ~8% (labels, letters)

    def _plan(self, state, qs, q_perms):
        """One prompt item per (question, option order): (rqs, items, plan) with plan[i] = (question key, order, number of options)."""
        from decider import systemone as S1
        from decider.infer import neutralize_options, Example, Q
        from decider.prompt import MAX_OPTIONS, build
        tok = self.d.m.tok
        layout = "schema_first" if getattr(self.d, "schema_first", False) and getattr(self.d, "eng", None) is not None else "state_first"
        rqs = {k: S1.render_question(v) for k, v in qs.items()}
        plain_ctx = S1.render_state(state)

        class _Keep:   # options in the given order, none dropped
            def shuffle(self, x): pass
            def sample(self, xs, k): return xs[:k]
        keep = _Keep()
        items, plan = [], []
        for k, qspec in qs.items():
            rq = rqs[k]
            opts_canon = list(rq["options"])
            item_temp = self._item_temp(qspec, opts_canon)
            for perm in q_perms.get(k, []):
                q_perm_spec = self._permute_qspec(qspec, perm)
                if self.read_twice_tokens and self._est_tokens(state, {k: q_perm_spec}) <= self.read_twice_tokens:
                    ctx_k = self._read_twice_single(state, q_perm_spec); self.read_twice_n = getattr(self, "read_twice_n", 0) + 1
                else:
                    ctx_k = plain_ctx
                opts_perm = [opts_canon[i] for i in perm]
                opts_feed = neutralize_options(opts_perm)[0] if self.d.neutralize_none else opts_perm
                it = build(Example(ctx_k, [Q(rq["question"], opts_feed, 0)], "infer"), tok, keep, max_options=MAX_OPTIONS,
                           max_ctx_tokens=self.max_state_tokens, layout=layout)
                it["_temp"] = item_temp
                items.append(it); plan.append((k, perm, len(opts_canon)))
        return rqs, items, plan

    def _score_batch(self, sub_items):
        """One forward pass over a batch of prompt items -> per-item option log-probabilities; halves the batch on out-of-memory."""
        from decider.model import collate
        torch = self.torch
        try:
            with torch.no_grad():
                bt = collate(sub_items, self.d.m.tok.pad_token_id)
                dev = self.d.dev
                lg = self.d.m.slot_logits(bt["input_ids"].to(dev), bt["attention_mask"].to(dev), bt["slot_idx"].to(dev), bt["slot_batch"].to(dev),
                                          bt["nopts"].to(dev), block_ids=bt["block_ids"].to(dev) if bt.get("block_ids") is not None else None)
                t_vec = torch.tensor([float(it.get("_temp", self.d.T)) for it in sub_items], dtype=lg.dtype, device=lg.device)[:, None]
                lpr = torch.log_softmax(lg / t_vec, -1).cpu()
                return [lpr[i, :sub_items[i]["nopts"][0]].tolist() for i in range(len(sub_items))]
        except torch.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if len(sub_items) == 1:
                raise Unsupported(f"out of memory on a single-question prompt of {len(sub_items[0]['ids'])} tokens")
            half = len(sub_items) // 2; self.splits = getattr(self, "splits", 0) + 1
            return self._score_batch(sub_items[:half]) + self._score_batch(sub_items[half:])

    def _score_items(self, items):
        """Items sorted by length, longest first, in batches of at most batch_tokens padded tokens -> (log-probabilities, largest batch)."""
        order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]), reverse=True)
        out = [None] * len(items)
        i, max_batch_tok = 0, 0
        while i < len(order):
            max_len = len(items[order[i]]["ids"])
            per = max(1, self.batch_tokens // max(1, max_len))
            chunk = order[i:i + per]
            sub = [items[j] for j in chunk]
            max_batch_tok = max(max_batch_tok, max_len * len(sub))
            for j, p in zip(chunk, self._score_batch(sub)):
                out[j] = p
            i += len(chunk)
        return out, max_batch_tok

    @staticmethod
    def _canon(plan, raw, per_q):
        for (k, perm, n_opts), p_perm in zip(plan, raw):
            p_canon = [0.0] * n_opts
            for j, orig_i in enumerate(perm):
                p_canon[orig_i] = float(p_perm[j])
            per_q[k].append(p_canon)

    def _run(self, state, qs):
        from decider import systemone as S1
        if not qs:
            return {"model": self.tag, "answers": {}, "usage": {"input_tokens": 0, "output_tokens": 0}}
        per_q = {k: [] for k in qs}
        rqs_all = {k: S1.render_question(v) for k, v in qs.items()}
        full_perms = {k: self._option_perms(len(rqs_all[k]["options"]), self.perm_tta) for k in qs}
        if self.perm_tta > 1 and self.perm_tta_thresh > 0.0:
            # first pass in the given order; the other orders only for questions whose top probability is under the threshold
            rqs, items, plan = self._plan(state, qs, {k: v[:1] for k, v in full_perms.items()})
            raw, max_batch_tok = self._score_items(items)
            all_items = list(items)
            extra = {}
            for (k, perm, n_opts), p_perm in zip(plan, raw):
                p_canon = [0.0] * n_opts
                for j, orig_i in enumerate(perm):
                    p_canon[orig_i] = float(p_perm[j])
                per_q[k].append(p_canon)
                mx = max(p_canon)
                exps = [math.exp(v - mx) for v in p_canon]
                if max(exps) / (sum(exps) or 1.0) < self.perm_tta_thresh and len(full_perms[k]) > 1:
                    extra[k] = full_perms[k][1:]
            if extra:
                _, items2, plan2 = self._plan(state, {k: qs[k] for k in extra}, extra)
                raw2, mb2 = self._score_items(items2)
                all_items.extend(items2); max_batch_tok = max(max_batch_tok, mb2)
                self._canon(plan2, raw2, per_q)
        else:
            rqs, items, plan = self._plan(state, qs, full_perms)
            raw, max_batch_tok = self._score_items(items)
            all_items = items
            self._canon(plan, raw, per_q)
        if self.torch.cuda.is_available() and max_batch_tok > 16000:
            self.torch.cuda.empty_cache()
        answers = {k: S1.format_answer(rqs[k], self._pool_log_probs(per_q[k], len(rqs[k]["options"]))) for k in qs}
        return {"model": self.tag, "answers": answers, "usage": {"input_tokens": S1.unique_tokens(all_items), "output_tokens": 0}}

    def synchronize(self):
        if self.torch.cuda.is_available(): self.torch.cuda.synchronize()

    def runtime(self):
        t = self.torch
        return {"device": t.cuda.get_device_name(0) if t.cuda.is_available() else "cpu", "torch": t.__version__, "dtype": "bf16"}
