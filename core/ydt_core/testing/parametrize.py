from collections.abc import Callable
from itertools import product

import pytest


def _parameter_id(name: str, index: int, value: object) -> str:
    if value is None or isinstance(value, str | int | float | bool):
        return str(value)
    if isinstance(value, type):
        return value.__name__
    return f"{name}{index}"


def parametrize_product(
    *,
    predicate: Callable[..., bool] | None = None,
    **dimensions: tuple[object, ...],
) -> pytest.MarkDecorator:
    """Parametrize a test with the valid cases from a Cartesian product."""
    if not dimensions:
        raise ValueError("parametrize_product requires at least one dimension")

    names = tuple(dimensions)
    parameters = []
    for indexed_values in product(
        *(tuple(enumerate(values)) for values in dimensions.values())
    ):
        indices = tuple(index for index, _ in indexed_values)
        values = tuple(value for _, value in indexed_values)
        case = dict(zip(names, values, strict=True))
        if predicate is None or predicate(**case):
            parameters.append(
                pytest.param(
                    *values,
                    id="-".join(
                        _parameter_id(name, index, value)
                        for name, index, value in zip(
                            names, indices, values, strict=True
                        )
                    ),
                )
            )

    if not parameters:
        raise ValueError("parametrize_product predicate rejected every case")

    return pytest.mark.parametrize(names, parameters)
