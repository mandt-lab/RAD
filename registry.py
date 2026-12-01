"""Global registry for pluggable modules (losses, models, etc.).

Classes register themselves via the ``register_module`` decorator and are
looked up by category and name with ``get_module``, so call sites don't need
to maintain hand-written name -> class dicts.
"""

import inspect
import logging

logger = logging.getLogger(__name__)

_REGISTRY = {}


def register_module(category, name):
    """Class decorator that registers the class under ``category``/``name``.

    Example:
        @register_module("losses", "REPA")
        class REPASILoss(SILoss):
            ...
    """
    def decorator(cls):
        registry = _REGISTRY.setdefault(category, {})
        if name in registry:
            raise ValueError(
                f"Duplicate registration for '{name}' in category '{category}' "
                f"(already registered: {registry[name].__name__})"
            )
        registry[name] = cls
        return cls
    return decorator


def get_module(category, name):
    """Return the class registered under ``category``/``name``."""
    if category not in _REGISTRY:
        raise KeyError(f"Unknown registry category '{category}'")
    registry = _REGISTRY[category]
    if name not in registry:
        raise KeyError(
            f"Unknown module '{name}' in category '{category}'. "
            f"Available: {sorted(registry)}"
        )
    return registry[name]


def _accepted_params(cls):
    """Collect keyword parameter names accepted by ``cls(...)``.

    Walks the MRO so parameters forwarded to parents via ``**kwargs``
    (e.g. ``REGSILoss -> REPASILoss -> SILoss``) are included; stops at the
    first ``__init__`` that does not accept ``**kwargs``.
    """
    accepted = set()
    for klass in cls.__mro__:
        if "__init__" not in klass.__dict__:
            continue
        has_var_keyword = False
        for pname, param in inspect.signature(klass.__dict__["__init__"]).parameters.items():
            if pname == "self":
                continue
            if param.kind is inspect.Parameter.VAR_KEYWORD:
                has_var_keyword = True
            elif param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                inspect.Parameter.KEYWORD_ONLY):
                accepted.add(pname)
        if not has_var_keyword:
            break
    return accepted


def build_module(category, name, config, **overrides):
    """Instantiate the registered class, passing only the ``config`` entries
    its constructor accepts.

    ``config`` is any mapping (e.g. a Hydra/OmegaConf node); keys that are not
    constructor parameters (e.g. ``name``, ``coeff_tag``) are ignored, so one
    config node can also carry options for other consumers. ``overrides`` are
    passed through unconditionally, on top of the config values.
    """
    cls = get_module(category, name)
    accepted = _accepted_params(cls)
    kwargs = {key: config[key] for key in config if key in accepted}
    ignored = [key for key in config if key not in accepted]
    if ignored:
        # Surfaces misspelled hyperparameter keys, which would otherwise
        # silently fall back to the constructor defaults
        logger.info(f"{cls.__name__}: config keys not in constructor (ignored): {ignored}")
    kwargs.update(overrides)
    return cls(**kwargs)
