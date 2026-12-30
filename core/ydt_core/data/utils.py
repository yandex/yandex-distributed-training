import torch

from ydt_core.data.batch import SequenceData


def zipcat_tensors(
    t1: torch.Tensor, t2: torch.Tensor, sd1: SequenceData, sd2: SequenceData
) -> torch.Tensor:
    """Cat underlying pairs of tensors, i.e. [cat(seq1, seq2) for seq1, seq2 in zip(seqs1, seqs2)]."""
    return torch.cat(
        [
            torch.cat([p1, p2], dim=0)
            for p1, p2 in zip(
                torch.split(t1, sd1.lengths_cpu.tolist(), dim=0),
                torch.split(t2, sd2.lengths_cpu.tolist(), dim=0),
                strict=True,
            )
        ],
        dim=0,
    )
