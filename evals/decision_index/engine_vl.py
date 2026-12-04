"""Cerno-VL engine (transformers, bf16): the image + text decision models Cerno-VL 2B v1.0 and Cerno-VL 4B v1.0.

    python -m decision_index vision pipeline --dir work/vision --engine evals.decision_index.engine_vl:CernoVLEngine \
        --option model=<checkpoint dir or Hub id> [--option revision=<commit>] --out runs/<name>

One request = a state, one or more `choice` questions and 0 or more images (paths under the suite directory, absolute paths,
`data:` URLs, raw base64, bytes or PIL images). Each question is one forward pass (questions are never packed together), in the
layout the models were trained on (`prompt_format: qwen35_qhbc_empty_think_v1`, Qwen3.5 chat turn with thinking closed):

    <|im_start|>user
    Question: {question}

    {images}Context:
    {state}

    Question: {question}

    Options:
    (A) {option 1}
    (B) {option 2}
    ...

    Think it through briefly, then answer with the option letter only.<|im_end|>
    <|im_start|>assistant
    <think>

    </think>

    Answer: (

`{images}` is one `<|vision_start|><|image_pad|><|vision_end|>` line per image, each preceded by an `[Image k]` line when a
request has two or more images (`multi_img_tags`). An empty state reads "Examine the attached image(s) to make a decision.";
a JSON state is written as JSON. Up to 10 options are labelled (A) to (J); 11 to 255 options use the 255 single-token labels of
the vendored decider label table. The criteria are rendered as given, in order (an option with no description shows its key):
for the Decision Index vision rows whose options are inside the image (`prompt.options_in_image`, criteria mapping each letter
to itself) that is "(A) A", "(B) B", ...; `prompt.readout` is not used, the readout is always the model's own "Answer: (".

Forward pass (`attention: bidir`): the image features are scattered into the input embeddings, 3-D M-RoPE positions are
computed from the image grids, the full-attention layers attend bidirectionally over the whole prompt (transformers'
`create_causal_mask(block_sequence_ids=...)` with a single block) and the Gated DeltaNet linear-attention layers stay causal.
The readout is the last-layer hidden state at the final "(" projected by the untied 255-way head `readout.safetensors` (not the
LM head), masked to the question's options, and a softmax at the shipped temperature of the option-count bucket: `temp_bin`
(2 options), `temp_mc` (3 to 10), `temp_wide` (11 to 255). One pass, no generation, no ensembling, no abstention.

Images: native resolution, capped at `max_pixels` (default 1,638,400 = the Decision Index vision cap). An image over the cap is
downscaled exactly as the kit's `decide` and `vllm-vl` engines do (aspect kept, LANCZOS, re-encoded as PNG for PNG sources and
JPEG quality 95 otherwise); smaller images go to the model's processor as their original bytes. `--option max_pixels=null`
turns the cap off. Every response's raw output records `image_pixels` (per image, as sent) and `image_tokens` (in the prompt),
which the kit's runner collects into `environment.json` `effective_image_budget`.

Settings come from the checkpoint's `decider_config.json` (local directory, or the Hub through `hf_hub_download`); engine
options override them: `temperature` (one value for every bucket), `temp_bin` / `temp_mc` / `temp_wide`, `max_pixels`,
`max_prompt_tokens` (default 65,536: a longer prompt is declared unsupported, nothing is truncated), `device`, `revision`."""
import io, json, math, os, sys, threading
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for p in (ROOT, os.path.join(ROOT, "third_party", "decider")):
    if p not in sys.path: sys.path.insert(0, p)
from decision_index.engines.base import Engine, Unsupported

MAX_PIXELS = 1638400          # the Decision Index vision cap: 1,600 x 32 x 32 pixels per image
PROMPT_FORMATS = ("qwen35_qhbc_empty_think_v1",)
IMG_TOKEN = "<|vision_start|><|image_pad|><|vision_end|>"
CHAT_PREFIX = "<|im_start|>user\n"
BODY_TAIL = "\n\nThink it through briefly, then answer with the option letter only."
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer: ("
EMPTY_STATE = "Examine the attached image(s) to make a decision."


# ---- images: the kit's cap (decision_index.vision.images.fit / capped), reproduced so the engine runs without the kit ----
def fit(w, h, max_pixels):
    """Largest size with the same aspect that holds at most `max_pixels` pixels (the kit's `fit`, unchanged)."""
    if not max_pixels or w * h <= max_pixels:
        return w, h
    s = (max_pixels / (w * h)) ** 0.5
    w2, h2 = max(1, int(w * s)), max(1, int(h * s))
    while w2 * h2 > max_pixels:
        if w2 >= h2:
            w2 -= 1
        else:
            h2 -= 1
    return w2, h2


def image_bytes(ref, root=None):
    """Raw bytes of an image given as bytes, a PIL image, a `data:` URL, a path (relative to `root` or absolute) or base64."""
    import base64, binascii
    from pathlib import Path
    if isinstance(ref, (bytes, bytearray)):
        return bytes(ref)
    if hasattr(ref, "save") and hasattr(ref, "size"):   # a PIL image: lossless PNG, so a downscale below is the same LANCZOS resize
        buf = io.BytesIO(); ref.save(buf, format="PNG"); return buf.getvalue()
    ref = str(ref)
    if ref.startswith("data:"):
        return base64.b64decode(ref.split(",", 1)[1])
    for p in ([Path(root) / ref] if root else []) + [Path(ref)]:
        try:
            if p.is_file():
                return p.read_bytes()
        except OSError:
            pass
    try:
        return base64.b64decode(ref, validate=True)
    except (binascii.Error, ValueError):
        raise FileNotFoundError(ref)


def capped(raw, max_pixels):
    """The kit's `capped`: original bytes when the image fits, else LANCZOS to the cap and re-encoded (PNG stays PNG, anything
    else JPEG quality 95)."""
    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:
        size = fit(im.width, im.height, max_pixels)
        if size == im.size:
            return raw
        fmt = "PNG" if im.format == "PNG" else "JPEG"
        out = im.convert("RGBA" if fmt == "PNG" and ("A" in im.mode or "transparency" in im.info) else "RGB").resize(size, Image.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    return buf.getvalue()


def load_image(ref, root=None, max_pixels=MAX_PIXELS):
    """RGB PIL image as the model sees it: capped at `max_pixels` (None or 0: uncapped), decoded, converted to RGB."""
    from PIL import Image
    raw = image_bytes(ref, root)
    im = Image.open(io.BytesIO(capped(raw, max_pixels) if max_pixels else raw))
    im.load()
    return im.convert("RGB")


def resize_policy(max_pixels):
    if not max_pixels:
        return "none: original image bytes, then the model's own processor"
    return (f"images over {max_pixels} pixels are downscaled to fit (aspect kept, LANCZOS; re-encoded as PNG for PNG sources, "
            "else JPEG quality 95); smaller images are sent as their original bytes; then the model's own processor")


def image_prefix(n, multi_img_tags=True):
    """One image placeholder line per image; with two or more images each is preceded by an "[Image k]" line."""
    if n <= 0:
        return ""
    s = IMG_TOKEN * n if (not multi_img_tags or n == 1) else "".join(f"[Image {k + 1}]\n{IMG_TOKEN}\n" for k in range(n))
    return s if s.endswith("\n") else s + "\n"


def build_sequence(proc, context, q_text, options, pils, multi_img_tags=True):
    """One question pass in the qwen35_qhbc_empty_think_v1 layout: token ids, multimodal token types and the processor's image
    tensors. The prefix (chat turn, question header, image placeholders) goes through the model's processor, which expands each
    placeholder to the image's tokens; the context, the question with its options and the tail are tokenised as two strings,
    exactly as the models were trained."""
    import torch
    from decider.prompt import LETTERS, NARROW, label_table
    tok = proc.tokenizer
    q_text = str(q_text or "").strip()
    pre = CHAT_PREFIX + (f"Question: {q_text}\n\n" if q_text else "") + image_prefix(len(pils), multi_img_tags)
    if pils:
        v = proc(images=list(pils), text=pre, return_tensors="pt")
        ids = v["input_ids"][0].tolist()
        img_id = tok.convert_tokens_to_ids("<|image_pad|>")
        mm = v["mm_token_type_ids"][0].tolist() if "mm_token_type_ids" in v else [int(t == img_id) for t in ids]
        pv, grid = v["pixel_values"], v["image_grid_thw"]
    else:
        ids = tok.encode(pre, add_special_tokens=False) if pre else []
        mm, pv, grid = [0] * len(ids), None, None
    ctx = "Context:\n" + context
    head = f"\n\nQuestion: {q_text}\n\nOptions:"
    if len(options) <= NARROW:
        body = tok.encode(ctx + head + "".join(f"\n({LETTERS[j]}) {o}" for j, o in enumerate(options)), add_special_tokens=False)
    else:
        _, label_ids, open_ids = label_table(tok)
        body = tok.encode(ctx + head, add_special_tokens=False)
        for j, o in enumerate(options):
            body += open_ids + [label_ids[j]] + tok.encode(f") {o}", add_special_tokens=False)
    tail = body + tok.encode(BODY_TAIL + CHAT_SUFFIX, add_special_tokens=False)
    ids, mm = ids + tail, mm + [0] * len(tail)
    if ids[-1] != tok.encode(" (", add_special_tokens=False)[-1]:
        raise RuntimeError("the prompt does not end at the readout slot")
    return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
            "mm_token_type_ids": torch.tensor([mm]), "pixel_values": pv, "image_grid_thw": grid}


def bucket_temperature(n, temps):
    return temps["temp_bin"] if n == 2 else temps["temp_mc"] if n <= 10 else temps["temp_wide"]


def checkpoint_file(model, name, revision=None):
    """A file of the checkpoint: from the local directory, else from the Hub (`hf_hub_download`)."""
    if os.path.isdir(model):
        p = os.path.join(model, name)
        if not os.path.isfile(p):
            raise FileNotFoundError(p)
        return p
    from huggingface_hub import hf_hub_download
    return hf_hub_download(model, name, revision=revision)


def vl_config(model, revision=None):
    """The checkpoint's decider_config.json, or {} when it has none."""
    try:
        with open(checkpoint_file(model, "decider_config.json", revision), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


class CernoVLEngine(Engine):
    name = "cerno-vl"
    question_types = ("choice",)
    latency = ("Device-synchronized in-process request wall time: image decode and cap, the model's processor, one forward pass "
               "per question, readout; excludes model loading.")

    def __init__(self, model=None, revision=None, temperature=None, temp_bin=None, temp_mc=None, temp_wide=None, max_pixels=MAX_PIXELS,
                 max_prompt_tokens=65536, device="cuda", image_root=None, **options):
        super().__init__(**options)
        if not model:
            raise ValueError("CernoVLEngine needs --option model=<checkpoint dir or Hub id>")
        import torch, transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from safetensors.torch import load_file
        from decider.prompt import MAX_OPTIONS
        self.torch, self.F, self.MAX_OPTIONS = torch, torch.nn.functional, MAX_OPTIONS
        self.model_path, self.revision, self.image_root, self.device = model, revision, image_root, device
        self.max_pixels = int(max_pixels) if max_pixels else None
        self.max_prompt_tokens = int(max_prompt_tokens)
        cfg = vl_config(model, revision)
        if cfg.get("reader") not in (None, "cerno-vl"):
            raise ValueError(f"{model} declares the {cfg.get('reader')!r} reader; CernoVLEngine reads Cerno-VL checkpoints only "
                             "(use evals.decision_index.engine.engine_for to pick the engine)")
        self.attention = cfg.get("attention", "causal")
        if self.attention not in ("bidir", "causal"):
            raise ValueError(f"attention {self.attention!r} is not supported by CernoVLEngine (bidir or causal)")
        self.prompt_format = cfg.get("prompt_format", PROMPT_FORMATS[0])
        if self.prompt_format not in PROMPT_FORMATS:
            raise ValueError(f"prompt_format {self.prompt_format!r} is not supported by CernoVLEngine ({PROMPT_FORMATS})")
        self.multi_img_tags = bool(cfg.get("multi_img_tags", True))
        self.temps = {k: float(cfg.get(k, 1.0)) for k in ("temp_bin", "temp_mc", "temp_wide")}
        if temperature is not None:
            self.temps = {k: float(temperature) for k in self.temps}
        for k, v in (("temp_bin", temp_bin), ("temp_mc", temp_mc), ("temp_wide", temp_wide)):
            if v is not None:
                self.temps[k] = float(v)

        kw = {"revision": revision} if revision else {}
        self.proc = AutoProcessor.from_pretrained(model, **kw)
        self.tok = self.proc.tokenizer
        self.lm = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, attn_implementation="sdpa", **kw).to(device).eval()
        hidden = int(self.lm.config.get_text_config().hidden_size)
        ro_path = checkpoint_file(model, cfg.get("readout_head", "readout.safetensors"), revision)
        w = load_file(ro_path, device="cpu")["weight"]
        if tuple(w.shape) != (MAX_OPTIONS, hidden):
            raise ValueError(f"readout head {tuple(w.shape)} does not match ({MAX_OPTIONS}, {hidden})")
        self.readout = w.to(device=device, dtype=torch.bfloat16)
        cap = getattr(self.lm.config.get_text_config(), "final_logit_softcapping", None) or getattr(self.lm.config, "final_logit_softcapping", None)
        self.softcap = float(cap) if cap else None
        self.image_token_id = self.lm.config.image_token_id
        self.lock = threading.Lock()
        self.tag = (model.rstrip("/").split("/")[-1]) if not os.path.isdir(model) else os.path.basename(os.path.abspath(model))
        ip = getattr(self.proc, "image_processor", None)
        budget = {"image_processor": type(ip).__name__ if ip is not None else None}
        for k in ("size", "min_pixels", "max_pixels", "patch_size", "merge_size", "temporal_patch_size"):
            v = getattr(ip, k, None)
            if v is not None:
                budget[k] = v if isinstance(v, (int, float, str)) else dict(v) if hasattr(v, "items") else str(v)
        try:
            import fla
            fla_version = fla.__version__
        except Exception:
            fla_version = None
        self.provenance = {
            "kind": "local-weights" if os.path.isdir(model) else "hub-weights", "model": model, "revision": revision,
            "engine": "evals/decision_index/engine_vl.py:CernoVLEngine", "reader": "cerno-vl", "dtype": "bf16",
            "attention": self.attention, "prompt_format": self.prompt_format, "multi_img_tags": self.multi_img_tags,
            "readout_head": f"{os.path.basename(ro_path)} {tuple(w.shape)}", "temperatures": dict(self.temps),
            "max_pixels": self.max_pixels, "image_resize": resize_policy(self.max_pixels), "processor_image_budget": budget,
            "max_prompt_tokens": self.max_prompt_tokens, "transformers": transformers.__version__, "flash_linear_attention": fla_version,
            "policy": ("one forward pass per choice question (2 to 255 options), images in request order, the state (or 'Examine the "
                       "attached image(s) to make a decision.' when empty) after the images, the criteria rendered in order as (A) ... "
                       "(prompt.options_in_image and prompt.readout are not used); full-attention layers bidirectional, linear-attention "
                       "layers causal; untied 255-way readout at 'Answer: (', softmax at the temperature of the option-count bucket; "
                       "no generation, no ensembling, no abstention; prompts over max_prompt_tokens are declared unsupported, never cut")}

    def context_text(self, state):
        if isinstance(state, str):
            return state.strip() or EMPTY_STATE
        if not state:
            return EMPTY_STATE
        return json.dumps(state, ensure_ascii=False)

    # ---- forward: image features into the embeddings, 3-D M-RoPE, bidirectional full-attention / causal linear-attention masks ----
    def hidden(self, kw):
        torch = self.torch
        core = self.lm.model
        input_ids, attn_2d = kw["input_ids"], kw["attention_mask"]
        if self.attention == "causal":
            args = {k: v for k, v in kw.items() if v is not None}
            return core(**args, use_cache=False).last_hidden_state
        from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
        embeds = core.get_input_embeddings()(input_ids)
        if kw.get("pixel_values") is not None:
            out = core.get_image_features(kw["pixel_values"], kw["image_grid_thw"], return_dict=True)
            image_embeds = torch.cat(out.pooler_output, dim=0).to(embeds.device, embeds.dtype)
            image_mask, _ = core.get_placeholder_mask(input_ids, inputs_embeds=embeds, image_features=image_embeds)
            embeds = embeds.masked_scatter(image_mask, image_embeds)
        core.rope_deltas = None
        position_ids = core.compute_3d_position_ids(input_ids=input_ids, inputs_embeds=embeds, image_grid_thw=kw.get("image_grid_thw"),
                                                    video_grid_thw=None, attention_mask=attn_2d, past_key_values=None,
                                                    mm_token_type_ids=kw.get("mm_token_type_ids"))
        text_pos = position_ids[0] if (position_ids is not None and position_ids.ndim == 3 and position_ids.shape[0] == 4) else None
        cfg = core.language_model.config
        stub = torch.empty(embeds.shape[0], embeds.shape[1], 0, dtype=torch.bfloat16, device=embeds.device)
        block_ids = torch.where(attn_2d.bool(), torch.zeros_like(attn_2d), torch.full_like(attn_2d, -1))   # one block: bidirectional
        masks = {"full_attention": create_causal_mask(config=cfg, inputs_embeds=stub, attention_mask=attn_2d, past_key_values=None,
                                                      position_ids=text_pos, block_sequence_ids=block_ids),
                 "linear_attention": create_recurrent_attention_mask(config=cfg, inputs_embeds=stub, attention_mask=attn_2d, past_key_values=None)}
        return core.language_model(input_ids=None, position_ids=position_ids, attention_mask=masks, past_key_values=None,
                                   inputs_embeds=embeds, use_cache=False).last_hidden_state

    def logits(self, kw, n):
        torch = self.torch
        with torch.inference_mode():
            kw = {k: (v.to(self.device) if v is not None else None) for k, v in kw.items()}
            h = self.hidden(kw)
            lg = self.F.linear(h[:, -1], self.readout).float()[0]   # bf16 product, then float32 (as trained)
            if self.softcap:
                lg = self.softcap * torch.tanh(lg / self.softcap)
            return lg[:n]

    # ---- requests ----
    def __call__(self, state, questions, images=(), prompt=None):
        checked = []
        for key, q in questions.items():
            if q.get("type") != "choice":
                raise Unsupported("CernoVLEngine answers choice questions only, not " + str(q.get("type")))
            crit = q.get("criteria") or {}
            if isinstance(crit, dict):
                keys = [str(k) for k in crit]
                opts = [str(v) if (v is not None and str(v).strip()) else str(k) for k, v in crit.items()]
            else:
                keys = opts = [str(x) for x in crit]
            if len(keys) < 2:
                raise Unsupported("a choice needs at least two options")
            if len(keys) > self.MAX_OPTIONS:
                raise Unsupported(f"choice with {len(keys)} options per choice exceeds the {self.MAX_OPTIONS} the readout supports")
            checked.append((key, q, keys, opts))
        with self.lock:
            pils = [load_image(r, self.image_root, self.max_pixels) for r in (images or [])]
            context = self.context_text(state)
            answers, raw = {}, {"image_pixels": [p.width * p.height for p in pils], "questions": {}}
            for key, q, keys, opts in checked:
                kw = build_sequence(self.proc, context, q.get("instructions", ""), opts, pils, self.multi_img_tags)
                n_tok = int(kw["input_ids"].shape[1])
                if n_tok > self.max_prompt_tokens:
                    raise Unsupported(f"a prompt of {n_tok} tokens exceeds the declared maximum context length of {self.max_prompt_tokens}")
                try:
                    lg = self.logits(kw, len(keys))
                except self.torch.OutOfMemoryError:
                    self.torch.cuda.empty_cache()
                    raise Unsupported(f"out of memory on a prompt of {n_tok} tokens")
                T = bucket_temperature(len(keys), self.temps)
                p = self.torch.softmax(lg / T, dim=-1).double().cpu().tolist()
                if not all(math.isfinite(x) for x in p):
                    raise RuntimeError("non-finite probabilities")
                s = sum(p)
                probs = {k: x / s for k, x in zip(keys, p)}
                answers[key] = {"type": "choice", "choice": max(probs, key=probs.get), "probabilities": probs}
                raw["questions"][key] = {"logits": [round(float(x), 6) for x in lg.cpu().tolist()], "temperature": T, "input_tokens": n_tok}
                raw["image_tokens"] = max(raw.get("image_tokens") or 0, int((kw["input_ids"] == self.image_token_id).sum()))
                raw["input_tokens"] = max(raw.get("input_tokens") or 0, n_tok)
        return {"model": self.tag, "answers": answers}, raw

    def batch(self, payloads):
        """The kit's runner hands over a chunk of rows: answered one at a time, in order (one request per forward pass)."""
        out = []
        for p in payloads:
            try:
                out.append(self(p.get("state"), p["questions"], images=p.get("images") or (), prompt=p.get("prompt")))
            except Exception as e:
                out.append(e)
        return out

    def warmup(self):
        warm = {"warmup": {"type": "choice", "instructions": "Which color is named?", "criteria": {"A": "red", "B": "blue"}}}
        for _ in range(2):
            self("The color is red.", warm)

    def synchronize(self):
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def runtime(self):
        t = self.torch
        return {"device": t.cuda.get_device_name(0) if t.cuda.is_available() else "cpu", "torch": t.__version__, "dtype": "bf16"}
