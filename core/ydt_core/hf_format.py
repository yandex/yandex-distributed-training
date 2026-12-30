from enum import StrEnum
from typing import overload


class HFFormat(StrEnum):
    DEFAULT = "default"
    LEGACY = "legacy"


@overload
def parse_checkpoint_format(value: str) -> tuple[bool, HFFormat]: ...


@overload
def parse_checkpoint_format(value: None) -> tuple[None, HFFormat]: ...


def parse_checkpoint_format(value: str | None) -> tuple[bool | None, HFFormat]:
    """Resolve the HF settings of a user-facing checkpoint format.

    None keeps runtime weights. The caller skips canonical conversion in that case.
    """
    match value:
        case "hf":
            return True, HFFormat.DEFAULT
        case "hf-legacy":
            return True, HFFormat.LEGACY
        case None:
            return None, HFFormat.DEFAULT
        case "canonical":
            return False, HFFormat.DEFAULT
        case _:
            raise ValueError(f"Unknown checkpoint format: {value}")
