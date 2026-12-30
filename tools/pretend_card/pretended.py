"""A graphics card that is not there. See __main__.py. A tensor on the card is a tensor on the processor with a mark."""
from contextlib import nullcontext
from types import SimpleNamespace
import sys
import threading

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

CARD, HOME = torch.device("cuda:0"), torch.device("cpu")
GB = 2 ** 30
MIXED = "Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!"
# The place of the first tensor decides, and the others may be elsewhere
ACROSS = {"copy_", "expand_as", "view_as", "reshape_as", "_has_compatible_shallow_copy_type", "is_same_size", "result_type", "can_cast"}
INPLACE = {f"__i{k}__" for k in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "and", "or", "xor", "lshift", "rshift")}
# Under autocast a card does these with 32 bits, whatever comes in. The list is in the documentation of torch.amp
FULL = set("""__pow__ __rdiv__ __rpow__ __rtruediv__ acos asin binary_cross_entropy_with_logits cosh cosine_embedding_loss cdist cosine_similarity
    cross_entropy cumprod cumsum dist erfinv exp expm1 group_norm hinge_embedding_loss huber_loss kl_div l1_loss layer_norm log log10 log_softmax log1p
    log2 logsumexp margin_ranking_loss mse_loss multilabel_margin_loss multi_margin_loss nll_loss norm normalize pdist poisson_nll_loss pow prod
    reciprocal rsqrt sinh smooth_l1_loss soft_margin_loss softmax softmin softplus sum renorm tan triplet_margin_loss vector_norm""".split())
HALF = torch.bfloat16, torch.float16
# Matrix products, forwards and backwards. See Round
PRODUCTS = set("""mm addmm bmm baddbmm addbmm mv addmv dot vdot matmul linear bilinear _trilinear einsum gru lstm _native_multi_head_attention
    _transformer_encoder_layer_fwd _scaled_dot_product_flash_attention_for_cpu _scaled_dot_product_flash_attention_for_cpu_backward
    convolution _convolution convolution_overrideable convolution_backward convolution_backward_overrideable""".split())
# These want even a single number to be on the card. Most others take one from the processor
STRICT = {"stack", "cat", "concat", "concatenate", "hstack", "vstack", "dstack", "column_stack"}
saved, loaded = set(), set()                    # where the numbers of marked tensors are, while a file is written or read


class Card(torch.Tensor):
    """A tensor on the pretended card."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return act(func, args, kwargs or {})


class Watch(TorchFunctionMode):
    """Sees every call of PyTorch, also those without a tensor, such as torch.zeros(3, device="cuda")."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        return act(func, args, kwargs or {})


class Round(TorchDispatchMode):
    """Every product of matrices in half precision is done with 32 bits and then rounded, for no two processors do it alike: one is as fast as
    with 32 bits, the next needs fifty times as long, and on a third the process ends (Windows says 3221225501, an unknown instruction)."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        kinds = {t.dtype for t in tensors([args, kwargs]) if t.is_floating_point()} if func.overloadpacket.__name__ in PRODUCTS else ()
        if len(kinds) != 1 or not kinds <= set(HALF):           # 32 bits already, or a mixture that a card does not take either
            return func(*args, **kwargs)
        with torch._C._DisableAutocast():
            return full(func(*full(args), **{k: full(v) for k, v in kwargs.items()}), [torch.float32], *kinds)


class Generator(torch.Generator):
    """Random numbers for the processor or for the pretended card."""

    def __new__(cls, device="cpu"):
        self = super().__new__(cls)
        self.on_card = bool(wants(device))
        return self

    @property
    def device(self):
        return CARD if self.on_card else HOME

    def set_state(self, state):
        if isinstance(state, Card):
            raise TypeError("RNG state must be a torch.ByteTensor")
        return super().set_state(state)


def wants(device):
    """True: the card. False: the processor. None: nothing was said."""
    if device is None:
        return None
    device = torch.device("cuda", device) if type(device) is int else torch.device(device)
    if device.type == "cuda" and device.index not in (None, 0):
        raise RuntimeError("CUDA error: invalid device ordinal. The pretended machine has one card")
    return device.type == "cuda"


def mark(x):
    if isinstance(x, torch.Tensor):
        return x if isinstance(x, Card) else x.as_subclass(Card)
    return type(x)(mark(y) for y in x) if isinstance(x, (tuple, list)) else x


def plain(x):
    if isinstance(x, Card):
        with torch._C.DisableTorchFunctionSubclass():
            return x.as_subclass(torch.Tensor)
    return type(x)(plain(y) for y in x) if isinstance(x, (tuple, list)) else x


def tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (tuple, list)):
        for y in x:
            yield from tensors(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from tensors(y)


def full(x, old=HALF, new=torch.float32):
    """Half precision becomes 32 bits, or the way back."""
    if isinstance(x, torch.Tensor):
        return x.to(new) if x.dtype in old else x
    return type(x)(full(y, old, new) for y in x) if isinstance(x, (tuple, list)) else x


def rows(func, args, name):
    """A recurrent layer. The library for the card wants one precision everywhere, and learns only in training mode."""
    kinds = {t.dtype for t in tensors(args) if t.is_floating_point()}
    if len(kinds) > 1:
        raise RuntimeError(f"Input and parameter tensors are not the same dtype, found {', '.join(sorted(map(str, kinds)))} (in {name})")
    with Round():
        out = func(*args)
    if len(args) > 6 and args[6] is False and out[0].requires_grad:

        def stop(_):
            raise RuntimeError("cudnn RNN backward can only be called in training mode")
        out[0].register_hook(stop)
    return mark(out)


def move(x, args, kwargs):
    """Tensor.to(...). To another place it is always a copy, as with a real card."""
    go = None

    def place(a):
        nonlocal go
        if isinstance(a, torch.Tensor):
            go = isinstance(a, Card)
        elif isinstance(a, (str, torch.device)) or type(a) is int:
            go = wants(a)
            return HOME
        return a
    args, kwargs = [place(a) for a in args], {k: place(a) if k in ("device", "other") else a for k, a in kwargs.items()}
    was = isinstance(x, Card)
    if go is None or go == was:
        out = x.to(*args, **kwargs)
        return mark(out) if was else out
    out = x.to(*args, **{**kwargs, "copy": True})
    return mark(out) if go else plain(out)


def twin(x, memo):
    """copy.deepcopy of a marked tensor."""
    if id(x) not in memo:
        new = mark(x.detach().clone()).requires_grad_(x.requires_grad)
        new.__dict__.update(x.__dict__)
        memo[id(x)] = new
    return memo[id(x)]


def become(x, value):
    """x.data = value takes x to the place of value. A model that goes to the card keeps its parameters this way."""
    weight = isinstance(x, torch.nn.Parameter)
    x.data = value
    x.__class__ = Card if isinstance(value, Card) else torch.nn.Parameter if weight else torch.Tensor
    if weight and isinstance(value, Card):
        x._is_param = True


def act(func, args, kwargs):
    with torch._C.DisableTorchFunctionSubclass():
        return _act(func, args, kwargs)


def _act(func, args, kwargs):
    name = getattr(func, "__name__", "")
    first = args[0] if args else None
    on = isinstance(first, Card)
    if name in ("__get__", "__set__"):
        what = func.__self__.__name__
        if name == "__set__" and what == "data":
            return become(*args)
        if on and name == "__get__" and what in ("device", "is_cuda", "is_cpu"):
            return dict(device=CARD, is_cuda=True, is_cpu=False)[what]
        if name == "__set__" and what == "grad" and args[1] is not None and on != isinstance(args[1], Card):
            raise RuntimeError("assigned grad has data of a different type")
        out = func(*args, **kwargs)
        return mark(out) if on else out
    if isinstance(first, torch.Tensor):
        if name == "to":
            return move(first, args[1:], kwargs)
        if name in ("cuda", "cpu"):
            return move(first, [name], {k: v for k, v in kwargs.items() if k != "device"})
        if name == "type_as":
            return move(first, args[1:2], {})
        if name == "pin_memory" and not on:
            return first
        if on and name in ("numpy", "__array__"):
            raise TypeError("can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to copy the tensor to host memory first.")
        if on and name == "get_device":
            return 0
        if on and name == "__deepcopy__":
            return twin(first, args[1])
        if on and name == "__reduce_ex__":
            saved.add(first.untyped_storage().data_ptr())
            return plain(first).__reduce_ex__(args[1])
    go = wants(kwargs.get("device"))
    if go:
        kwargs = {**kwargs, "device": HOME}
    if name in ("tensor", "as_tensor", "asarray"):
        if isinstance(first, torch.Tensor):
            place = on if go is None else go
            out = move(first, [CARD if place else HOME], {})
            return func(out, *args[1:], **{k: v for k, v in kwargs.items() if k != "device"}) if not place else mark(func(out, *args[1:], **kwargs))
        out = func(*args, **kwargs)
        return mark(out) if go else out
    if name in ("__getitem__", "__setitem__"):
        index = list(tensors(args[1]))
        if not on and any(isinstance(t, Card) for t in index):
            raise RuntimeError("indices should be either on cpu or on the same device as the indexed tensor (cpu)")
        if index and any(isinstance(t, Card) != on and t.dim() for t in tensors(args[2:])):
            raise RuntimeError(MIXED + " (values that go to places given by a tensor)")
        out = func(*args, **kwargs)
        return mark(out) if on else out
    every = [t for a in (args, kwargs) for t in tensors(a)]
    cards = sum(isinstance(t, Card) for t in every)
    if 0 < cards < len(every) and name not in ACROSS:
        writes = name in INPLACE or name.endswith("_") and not name.endswith("__")
        if writes and not on or any(not isinstance(t, Card) and (t.dim() or name in STRICT) for t in every):
            raise RuntimeError(f"{MIXED} (in {name}: {', '.join(('card ' if isinstance(t, Card) else 'processor ') + str(tuple(t.shape)) for t in every[:8])})")
    place = go if go is not None else on if name in ACROSS else cards > 0
    dice = kwargs.get("generator")
    if dice is not None and getattr(dice, "on_card", False) != place:
        kind = ("cpu", "cuda") if place else ("cuda", "cpu")
        raise RuntimeError(f"Expected a '{kind[1]}' device type for generator but found '{kind[0]}'")
    if place and name in ("gru", "lstm", "rnn_tanh", "rnn_relu"):
        return rows(func, args, name)
    if cards and torch.is_autocast_enabled("cpu"):
        if name == "binary_cross_entropy":
            raise RuntimeError("torch.nn.functional.binary_cross_entropy and torch.nn.BCELoss are unsafe to autocast")
        if name in FULL:
            args, kwargs = full(args), {k: full(v) for k, v in kwargs.items()}
    half = name in ("backward", "grad") or cards and torch.is_autocast_enabled("cpu") or any(t.dtype in HALF for t in every)
    with Round() if half else nullcontext():
        out = func(*args, **kwargs)
    if name == "__iter__":
        return iter([mark(x) for x in out]) if on else out
    return mark(out) if place else plain(out) if go is False else out


def install():
    """Give the PyTorch of this process a pretended card."""
    cuda, calls = torch.cuda, [0]

    def fraction(part, device=None):
        if not isinstance(part, float):
            raise TypeError("Invalid type for fraction argument, must be `float`")
        if not 0 <= part <= 1:
            raise ValueError(f"Invalid fraction value: {part}. Allowed range: 0~1")

    def used(device=None):
        calls[0] += 1
        return int(min(5 + calls[0], 11) * GB)

    nothing = "synchronize empty_cache reset_peak_memory_stats reset_max_memory_allocated init set_device ipc_collect manual_seed manual_seed_all"
    for name in nothing.split():
        setattr(cuda, name, lambda *a, **k: None)
    for name in "max_memory_allocated memory_allocated max_memory_reserved memory_reserved".split():
        setattr(cuda, name, used)
    about = SimpleNamespace(name="a pretended card", total_memory=12 * GB, major=8, minor=9, multi_processor_count=56)
    cuda.is_available, cuda.device_count, cuda.current_device, cuda.is_initialized = lambda: True, lambda: 1, lambda: 0, lambda: True
    cuda.get_device_name, cuda.get_device_properties = lambda device=None: about.name, lambda device=None: about
    cuda.mem_get_info = lambda device=None: (11 * GB, 12 * GB)
    cuda.is_bf16_supported = lambda including_emulation=True: True
    cuda.set_per_process_memory_fraction = fraction
    cuda.memory_stats, cuda.memory_summary = lambda device=None: {}, lambda *a, **k: ""
    cuda.get_rng_state, cuda.set_rng_state = lambda device=None: torch.get_rng_state(), lambda state, device=None: None
    cuda.device, cuda.device_of = lambda device: nullcontext(), lambda x: nullcontext()
    cuda.is_current_stream_capturing = lambda: False
    torch.backends.cudnn.is_acceptable = lambda x: False
    torch.Generator = Generator
    torch.compile = lambda model=None, **k: model if model is not None else lambda f: f
    half = torch.autocast.__init__
    torch.autocast.__init__ = lambda self, kind, *a, **k: half(self, "cpu" if wants(kind) else kind, *a, **k)
    state = torch.set_rng_state

    def set_rng_state(new):
        if isinstance(new, Card):
            raise TypeError("RNG state must be a torch.ByteTensor")
        state(new)
    torch.set_rng_state = torch.random.set_rng_state = set_rng_state

    def restore(storage, location):
        if location.startswith("cuda"):
            wants(location)
            loaded.add(storage.data_ptr())
            return storage
    torch.serialization.register_package(1, lambda storage: "cuda:0" if storage.data_ptr() in saved else None, restore)
    save, load = torch.save, torch.load

    def put(*a, **k):
        saved.clear()
        try:
            return save(*a, **k)
        finally:
            saved.clear()

    def place(x):
        if isinstance(x, torch.Tensor):
            return mark(x) if x.untyped_storage().data_ptr() in loaded else x
        if isinstance(x, dict):
            for key in list(x):
                x[key] = place(x[key])
            return x
        return type(x)(place(y) for y in x) if isinstance(x, (tuple, list)) else x

    def take(*a, **k):
        loaded.clear()
        try:
            return place(load(*a, **k))
        finally:
            loaded.clear()
    torch.save, torch.load = put, take
    Watch().__enter__()
    begin = threading.Thread._bootstrap_inner

    def with_watch(self):
        with Watch():
            begin(self)
    threading.Thread._bootstrap_inner = with_watch
    print("tools.pretend_card: this process has a graphics card that does not exist", file=sys.stderr, flush=True)
