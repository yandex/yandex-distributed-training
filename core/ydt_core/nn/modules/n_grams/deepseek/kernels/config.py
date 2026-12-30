import torch


def get_max_smem_per_sm() -> int:
    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).shared_memory_per_multiprocessor


def get_max_smem_per_block() -> int:
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    # This runtime property is missing from the PyTorch type stubs.
    return int(getattr(properties, "shared_memory_per_block_optin"))  # noqa: B009
