import contextlib
from collections.abc import Callable, Generator
from typing import Any, ParamSpec, TypeVar, cast

import jaxtyping
from jaxtyping import jaxtyped as _original_jaxtyped

P = ParamSpec("P")
R = TypeVar("R")


def jaxtyped(*args: Any, **kwargs: Any) -> Callable[[Callable[P, R]], Callable[P, R]]:
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        if jaxtyping.config.jaxtyping_disable:
            return func
        else:
            actual_decorator = _original_jaxtyped(*args, **kwargs)
            return cast("Callable[P, R]", actual_decorator(func))

    return decorator


@contextlib.contextmanager
def jaxtyping_disable() -> Generator[None, None, None]:
    jaxtyping_disable = jaxtyping.config.jaxtyping_disable
    jaxtyping.config.jaxtyping_disable = True
    try:
        yield
    finally:
        jaxtyping.config.jaxtyping_disable = jaxtyping_disable
