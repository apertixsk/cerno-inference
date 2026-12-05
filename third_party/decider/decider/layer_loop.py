"""Inference-only layer loop for decider checkpoints (Cerno 2B v1.0, Cerno 4B v1.3).

A band of decoder layers is run more than once on the same prompt, with no new parameters: the looped-layer idea of Fastino's GLiDE
models ("Recurrent Looped Transformers", fastino.ai, 2026), re-implemented here as forward hooks on our own model. OFF unless asked
for: nothing here runs, and no hook exists, until a caller attaches a loop (Decider(..., layer_loop=spec), or decider_config.json's
`layer_loop`). The default forward is untouched.

Spec: "a-b,c-d:P" = bands [a, b] and [c, d] (0-based, inclusive decoder-layer indices), P passes of each band.
Cerno 2B v1.0 (24 layers): "8-13,14-19:2"; Cerno 4B v1.3 (32 layers): "12-17,18-23:2".

Semantics: for each band in order, x_0 = the hidden states entering layer a, G = layers a..b with their usual weights,
    x_k = (1 - 1/P) * x_{k-1} + (1/P) * G(x_{k-1}),   k = 1 .. P   (a damped Euler step 1/P),
computed in fp32 and cast back to the model dtype; x_P goes on to layer b + 1. The first G(x_0) is the normal pass. A later band
starts from an earlier band's output. Every pass reuses each layer's own call arguments from the normal pass: the attention mask of
its layer type (the bidirectional or block 4-D mask for full attention, the 2-D padding mask for linear attention), the rotary
position embeddings and the position ids, so masks and positions are exactly those of the normal forward. With P = 2:
x_2 = 0.25 x_0 + 0.25 G(x_0) + 0.5 G(0.5 x_0 + 0.5 G(x_0)).
P = 1 is the normal forward exactly: x_1 = 0 * x_0 + 1 * G(x_0) = G(x_0) in fp32, and a bf16 value cast to fp32 and back is unchanged.

Gated DeltaNet (linear-attention) layers inside a band, in a single full forward without a cache:
- decider runs every forward with use_cache=False and past_key_values=None when a loop is attached (DecisionModel.slot_logits). A
  Qwen3.5 Gated DeltaNet layer then keeps no state between calls: its causal short convolution starts from zero padding, its chunked
  gated-delta-rule scan starts from a zero recurrent state and runs over all T positions, and nothing is written back. Its output is a
  pure function of the whole input sequence.
- So a second pass of a band re-scans the entire prompt from a zero state on the updated hidden states x_{k-1}. It does not continue
  the first pass's recurrence: pass 2's state at position t is built from pass-2 inputs at positions <= t only.
- Causality and blocks are preserved: each looped operation reads only what the normal one reads (the scan reads positions <= t, the
  full-attention layers read what their mask allows), and the interpolation is per position.
- Padding: decider right-pads; every pass of a Gated DeltaNet layer applies the same 2-D padding mask to its input.
- Cost: an extra pass of a band is a full pass of its layers over all T tokens: bands of 2 x 6 layers add 12 layer calls (24 -> 36
  for the 2B, 32 -> 44 for the 4B).
- Not compatible with a K/V or recurrent-state cache (the CUDA-graph decider.engine.Engine, vLLM prefix caching): a cached run would
  need separate states for every pass of every looped layer. A loop therefore refuses past_key_values / use_cache, and Decider uses
  its eager DecisionModel path when a loop is set.

Mechanism: forward pre-hooks (with kwargs) on the layers of each band record the normal pass's call (the arguments after the hidden
states, and the keyword arguments); the band's first layer also keeps x_0. A forward hook on the band's last layer receives G(x_0),
runs the extra passes by calling the same layer modules with the recorded arguments (the hooks are inert during the re-run),
interpolates in fp32 and returns x_P, which the model passes on to layer b + 1. Hooks on the text model clear every band's state at the
start and at the end of each forward, the end one also when the forward raises (always_call), so a forward that failed mid-band (e.g.
an out-of-memory the engine catches and retries with fewer items) releases its hidden states and masks at once. No weight, module,
state_dict or forward function is changed; LayerLoop.detach() removes every hook.
"""
import re

import torch

SUPPORTED_LAYER_TYPES = {"full_attention", "linear_attention"}   # the Qwen3.5 hybrid analysed above


def parse_spec(spec):
    """'12-17,18-23:2' -> ([(12, 17), (18, 23)], 2). Bands 0-based inclusive, in order, non-overlapping; P an integer >= 1."""
    s = str(spec).strip().replace(" ", "")
    m = re.fullmatch(r"(\d+-\d+(?:,\d+-\d+)*):(\d+)", s)
    if not m:
        raise ValueError(f"layer_loop spec {spec!r}: expected 'a-b[,c-d...]:P', e.g. '12-17,18-23:2'")
    bands = [tuple(int(x) for x in b.split("-")) for b in m.group(1).split(",")]
    passes = int(m.group(2))
    if passes < 1:
        raise ValueError(f"layer_loop spec {spec!r}: P must be >= 1")
    prev = -1
    for a, b in bands:
        if a > b:
            raise ValueError(f"layer_loop spec {spec!r}: band {a}-{b} has a > b")
        if a <= prev:
            raise ValueError(f"layer_loop spec {spec!r}: bands must be in order and must not overlap")
        prev = b
    return bands, passes


def _text_model(model):
    """The module holding the decoder layers: DecisionModel -> .lm; *ForCausalLM -> .model; *ForConditionalGeneration -> .model.language_model."""
    lm = getattr(model, "lm", model)
    tm = getattr(lm, "model", lm)
    if not hasattr(tm, "layers") and hasattr(tm, "language_model"):
        tm = tm.language_model
    if not hasattr(tm, "layers"):
        raise NotImplementedError(f"layer_loop: no decoder layer list found on {type(lm).__name__}")
    return tm


class _Band:
    def __init__(self, layers, a, b, passes):
        self.layers, self.a, self.b, self.P = layers, a, b, passes
        self.x0 = None
        self.calls = {}          # layer index -> (args after the hidden states, kwargs) of the normal pass
        self.rerun = False       # True while the extra passes run: hooks do nothing

    def pre(self, i):
        def hook(module, args, kwargs):
            if self.rerun:
                return None
            if kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
                raise NotImplementedError("layer_loop runs only in a cache-free forward (use_cache=False, no past_key_values)")
            if args:
                x, rest = args[0], tuple(args[1:])
                kw = dict(kwargs)
            else:   # hidden states passed by keyword
                kw = dict(kwargs); x = kw.pop("hidden_states"); rest = ()
            if i == self.a:
                self.x0 = x
            self.calls[i] = (rest, kw)
            return None
        return hook

    def step(self, prev, g):
        """(1 - 1/P) * prev + (1/P) * g in fp32, cast back to prev's dtype (GLiDE's interpolation)."""
        w = 1.0 / self.P
        return ((1.0 - w) * prev.float() + w * g.float()).to(prev.dtype)

    def post(self):
        def hook(module, args, kwargs, output):
            if self.rerun:
                return None
            tup = isinstance(output, tuple)
            g = output[0] if tup else output
            x0, calls = self.x0, self.calls
            self.x0, self.calls = None, {}
            if x0 is None or len(calls) != self.b - self.a + 1:
                raise RuntimeError(f"layer_loop band {self.a}-{self.b}: the normal pass did not run every layer of the band")
            x = self.step(x0, g)
            self.rerun = True
            try:
                for _ in range(self.P - 1):
                    h = x
                    for j in range(self.a, self.b + 1):
                        rest, kw = calls[j]
                        h = self.layers[j](h, *rest, **kw)
                        if isinstance(h, tuple):
                            h = h[0]
                    x = self.step(x, h)
            finally:
                self.rerun = False
            return (x,) + tuple(output[1:]) if tup else x
        return hook


class LayerLoop:
    """Handle of an attached loop: .spec, .bands, .passes, .extra_layer_calls(), .detach()."""

    def __init__(self, model, spec):
        self.spec = str(spec)
        self.bands, self.passes = parse_spec(spec)
        tm = _text_model(model)
        layers = tm.layers
        n = len(layers)
        types = list(getattr(tm.config, "layer_types", None) or [])
        if not types or not set(types) <= SUPPORTED_LAYER_TYPES:
            raise NotImplementedError(f"layer_loop is written for the Qwen3.5 full / linear-attention hybrid; layer types {sorted(set(types))}")
        for a, b in self.bands:
            if b >= n:
                raise ValueError(f"layer_loop band {a}-{b}: the model has {n} decoder layers (0 .. {n - 1})")
        self.n_layers = n
        self.layer_types = {(a, b): [types[i] for i in range(a, b + 1)] for a, b in self.bands}
        self._handles = []; self._bands = []
        def reset(module, args, kwargs):   # start of every forward of the text model: no state survives a failed pass
            for band in self._bands:
                band.x0, band.calls, band.rerun = None, {}, False
            return None
        self._handles.append(tm.register_forward_pre_hook(reset, with_kwargs=True))
        def clear(module, args, kwargs, output=None):   # end of every forward, also one that raised: free a failed pass's tensors now
            reset(module, args, kwargs)
            return None
        self._handles.append(tm.register_forward_hook(clear, with_kwargs=True, always_call=True))
        for a, b in self.bands:
            band = _Band(layers, a, b, self.passes); self._bands.append(band)
            for i in range(a, b + 1):
                self._handles.append(layers[i].register_forward_pre_hook(band.pre(i), with_kwargs=True))
            self._handles.append(layers[b].register_forward_hook(band.post(), with_kwargs=True))

    def extra_layer_calls(self):
        return sum(b - a + 1 for a, b in self.bands) * (self.passes - 1)

    def describe(self):
        return {"spec": self.spec, "bands": [list(b) for b in self.bands], "passes": self.passes, "n_layers": self.n_layers,
                "layer_calls": self.n_layers + self.extra_layer_calls(),
                "band_layer_types": {f"{a}-{b}": t for (a, b), t in self.layer_types.items()}}

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def attach(model, spec):
    """Attach a loop to a DecisionModel (or a HF causal LM). Returns the LayerLoop handle; handle.detach() restores the plain forward."""
    return LayerLoop(model, spec)
