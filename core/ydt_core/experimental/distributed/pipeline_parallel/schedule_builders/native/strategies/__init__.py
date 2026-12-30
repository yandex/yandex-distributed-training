from .base import ScheduleOrderingStrategy as ScheduleOrderingStrategy
from .sequential import SequentialOrderingStrategy
from .zero_bubble import ZeroBubbleOrderingStrategy

ORDERING_STRATEGIES: dict[str, type[ScheduleOrderingStrategy]] = {
    "sequential": SequentialOrderingStrategy,
    "zero_bubble": ZeroBubbleOrderingStrategy,
}


def build_ordering_strategy(
    strategy: str | ScheduleOrderingStrategy,
) -> ScheduleOrderingStrategy:
    if isinstance(strategy, ScheduleOrderingStrategy):
        return strategy
    strategy_name = strategy.lower().strip()
    strategy_cls = ORDERING_STRATEGIES.get(strategy_name)
    if strategy_cls is None:
        raise ValueError(
            f"Unknown ordering strategy {strategy!r}; allowed: {list(ORDERING_STRATEGIES.keys())}"
        )
    return strategy_cls()
