import deep_gemm as dg  # type: ignore[import-untyped]
import torch


def sacrifice_deepgemm_sms(value: int) -> None:
    """Reserve GPU SMs by reducing DeepGEMM's active SM count.

    Args:
        value: Number of streaming multiprocessors to keep free.

    Notes:
        Effective SMs used by DeepGEMM become
        ``device_sm_count - value``. Useful to reduce contention with other
        concurrent kernels/communication streams.
    """
    num_sms = torch.cuda.get_device_properties().multi_processor_count
    if not 0 <= value < num_sms:
        raise ValueError(f"DeepGEMM SM carveout must be in [0, {num_sms}), got {value}")

    dg.set_num_sms(num_sms - value)


_MAX_E4M3_VAL = torch.finfo(torch.float8_e4m3fn).max
_MAX_FP32_VAL = torch.finfo(torch.float32).max


TMA_ALIGN = 128
