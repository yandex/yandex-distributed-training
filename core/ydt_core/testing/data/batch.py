from typing import cast

import torch

from ydt_core.data.batch import LMBatch
from ydt_core.data.sample import LMSample


def lm_batch_factory(
    device_type: str,
    vocab_size: int = 1024,
    batch_size: int = 128,
    max_num_samples: int = 16,
) -> LMBatch:
    num_samples = cast("int", torch.randint(1, max_num_samples + 1, (1,)).item())
    return LMBatch.from_list_of_samples(
        [
            LMSample(
                input_ids=torch.randint(0, vocab_size, (sample_size,)),
                position_indices=torch.arange(sample_size),
                index=index,
                labels=torch.randint(0, vocab_size, (sample_size,)),
            )
            for index, sample_size in enumerate(
                torch.unique(
                    torch.multinomial(
                        torch.full((num_samples,), fill_value=1 / num_samples),
                        num_samples=batch_size,
                        replacement=True,
                    ),
                    return_counts=True,
                )[1]
            )
        ]
    ).to(torch.device(device_type))
