from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .balancer import VisionTask

type Grid = tuple[int, int, int]
type Span = tuple[int, int]  # start, size


@dataclass(frozen=True, slots=True)
class Owner:
    source: int
    cp_rank: int
    count: int


@dataclass(frozen=True, slots=True)
class _Image:
    source: int
    destination: int
    grid: Grid
    patches: Span
    embeddings: Span


@dataclass(frozen=True, slots=True)
class VisionDispatchPlan:
    image_send_spans: tuple[Span | None, ...]
    image_input_splits: tuple[int, ...]
    image_output_splits: tuple[int, ...]
    local_grids: tuple[Grid, ...]
    images_need_exchange: bool
    embedding_send_spans: tuple[Span, ...]
    embedding_input_splits: tuple[int, ...]
    embedding_output_splits: tuple[int, ...]
    restore_spans: tuple[Span, ...]
    sentinel_span: Span
    embeddings_need_exchange: bool
    expected_embedding_count: int


@dataclass(frozen=True, slots=True)
class _ImageTransfer:
    send_spans: tuple[Span | None, ...]
    input_splits: tuple[int, ...]
    output_splits: tuple[int, ...]
    local_grids: tuple[Grid, ...]
    encoded_starts: tuple[int, ...]
    dummy_embedding_start: int
    expected_embedding_count: int
    needs_exchange: bool


@dataclass(frozen=True, slots=True)
class _EmbeddingTransfer:
    send_spans: tuple[Span, ...]
    input_splits: tuple[int, ...]
    output_splits: tuple[int, ...]
    restore_spans: tuple[Span, ...]
    sentinel_span: Span
    needs_exchange: bool


def _group_owners(
    owners: Sequence[Owner], world_size: int
) -> list[list[tuple[int, int, int]]]:
    owners_by_source: list[list[tuple[int, int, int]]] = [[] for _ in range(world_size)]
    for owner_rank, owner in enumerate(owners):
        owners_by_source[owner.source].append((owner.cp_rank, owner_rank, owner.count))
    for source_owners in owners_by_source:
        source_owners.sort()
    return owners_by_source


def _build_images(
    grids: Sequence[tuple[int, int, int, int]],
    rank_to_node: Sequence[int],
    merge_size: int,
    cost_fn: Callable[[int], int],
    balancer: Callable[[Sequence[VisionTask], Sequence[int]], list[int]],
) -> tuple[list[_Image], list[list[int]]]:
    world_size = len(rank_to_node)
    patch_counts: list[int] = []
    embedding_counts: list[int] = []
    costs: dict[int, int] = {}
    tasks: list[VisionTask] = []
    for source, temporal, height, width in grids:
        patch_count = temporal * height * width
        embedding_count = temporal * (height // merge_size) * (width // merge_size)
        patch_counts.append(patch_count)
        embedding_counts.append(embedding_count)
        if patch_count not in costs:
            costs[patch_count] = cost_fn(patch_count)
        tasks.append(VisionTask(source, costs[patch_count]))

    destinations = balancer(tasks, rank_to_node)
    if len(destinations) != len(grids):
        raise ValueError(
            "Vision balancer must return one destination per image: "
            f"got {len(destinations)} destinations for {len(grids)} images"
        )
    invalid_destinations = sorted(
        {
            destination
            for destination in destinations
            if not 0 <= destination < world_size
        }
    )
    if invalid_destinations:
        raise ValueError(
            "Vision balancer returned destinations outside the compute group "
            f"[0, {world_size}): {invalid_destinations}"
        )

    patch_cursors = [0] * world_size
    embedding_cursors = [0] * world_size
    images: list[_Image] = []
    images_by_source: list[list[int]] = [[] for _ in range(world_size)]
    for image_index, (
        (source, temporal, height, width),
        destination,
        patch_count,
        embedding_count,
    ) in enumerate(
        zip(
            grids,
            destinations,
            patch_counts,
            embedding_counts,
            strict=True,
        )
    ):
        images.append(
            _Image(
                source=source,
                destination=destination,
                grid=(temporal, height, width),
                patches=(patch_cursors[source], patch_count),
                embeddings=(embedding_cursors[source], embedding_count),
            )
        )
        images_by_source[source].append(image_index)
        patch_cursors[source] += patch_count
        embedding_cursors[source] += embedding_count
    return images, images_by_source


def _append_embedding_routes(
    source: int,
    images: Sequence[_Image],
    image_indices: Sequence[int],
    source_owners: Sequence[tuple[int, int, int]],
    encoded_starts: Sequence[int],
    rank: int,
    send_by_rank: list[list[Span]],
    recv_sizes: list[int],
    restore_routes: list[tuple[int, int, int, int]],
) -> bool:
    requested = sum(count for _, _, count in source_owners)
    produced = 0
    if image_indices:
        last_start, last_size = images[image_indices[-1]].embeddings
        produced = last_start + last_size
    if requested != produced:
        raise ValueError(
            "Image token count does not match adapter output count for source "
            f"rank {source}: requested {requested}, produced {produced}"
        )

    needs_exchange = False
    owner_offset = 0
    image_position = 0
    owner_position = 0
    while image_position < len(image_indices) and owner_position < len(source_owners):
        image_index = image_indices[image_position]
        image = images[image_index]
        image_start, image_size = image.embeddings
        _, receiver, owner_size = source_owners[owner_position]
        image_end = image_start + image_size
        owner_end = owner_offset + owner_size
        overlap_start = max(image_start, owner_offset)
        overlap_end = min(image_end, owner_end)
        if overlap_start < overlap_end:
            size = overlap_end - overlap_start
            needs_exchange = needs_exchange or image.destination != receiver
            if image.destination == rank:
                encoded_start = encoded_starts[image_index]
                send_by_rank[receiver].append(
                    (encoded_start + overlap_start - image_start, size)
                )
            if receiver == rank:
                sender = image.destination
                restore_routes.append(
                    (
                        overlap_start - owner_offset,
                        sender,
                        recv_sizes[sender],
                        size,
                    )
                )
                recv_sizes[sender] += size
        if image_end <= owner_end:
            image_position += 1
        if owner_end <= image_end:
            owner_position += 1
            owner_offset = owner_end
    return needs_exchange


def _build_image_transfer(
    images: Sequence[_Image],
    world_size: int,
    rank: int,
    merge_size: int,
) -> _ImageTransfer:
    dummy_patch_count = merge_size**2
    send_by_rank: list[list[Span | None]] = [[] for _ in range(world_size)]
    recv_by_rank: list[list[int]] = [[] for _ in range(world_size)]
    for image_index, image in enumerate(images):
        if image.source == rank:
            send_by_rank[image.destination].append(image.patches)
        if image.destination == rank:
            recv_by_rank[image.source].append(image_index)
    send_by_rank[rank].insert(0, None)

    local_grids: list[Grid] = []
    encoded_starts = [-1] * len(images)
    expected_embedding_count = 0
    dummy_embedding_start = -1
    output_splits: list[int] = []
    for source, received_indices in enumerate(recv_by_rank):
        output_size = 0
        if source == rank:
            output_size += dummy_patch_count
            dummy_embedding_start = expected_embedding_count
            expected_embedding_count += 1
            local_grids.append((1, merge_size, merge_size))
        for image_index in received_indices:
            image = images[image_index]
            output_size += image.patches[1]
            encoded_starts[image_index] = expected_embedding_count
            expected_embedding_count += image.embeddings[1]
            local_grids.append(image.grid)
        output_splits.append(output_size)

    return _ImageTransfer(
        send_spans=tuple(span for spans in send_by_rank for span in spans),
        input_splits=tuple(
            sum(dummy_patch_count if span is None else span[1] for span in spans)
            for spans in send_by_rank
        ),
        output_splits=tuple(output_splits),
        local_grids=tuple(local_grids),
        encoded_starts=tuple(encoded_starts),
        dummy_embedding_start=dummy_embedding_start,
        expected_embedding_count=expected_embedding_count,
        needs_exchange=any(image.source != image.destination for image in images),
    )


def _build_embedding_transfer(
    images: Sequence[_Image],
    images_by_source: Sequence[Sequence[int]],
    owners_by_source: Sequence[Sequence[tuple[int, int, int]]],
    image_transfer: _ImageTransfer,
    owners: Sequence[Owner],
    rank: int,
) -> _EmbeddingTransfer:
    world_size = len(owners)
    send_by_rank: list[list[Span]] = [[] for _ in range(world_size)]
    send_by_rank[rank].append((image_transfer.dummy_embedding_start, 1))
    recv_sizes = [0] * world_size
    recv_sizes[rank] = 1
    restore_routes: list[tuple[int, int, int, int]] = []
    needs_exchange = False
    for source in range(world_size):
        needs_exchange = (
            _append_embedding_routes(
                source,
                images,
                images_by_source[source],
                owners_by_source[source],
                image_transfer.encoded_starts,
                rank,
                send_by_rank,
                recv_sizes,
                restore_routes,
            )
            or needs_exchange
        )

    recv_starts = [0] * world_size
    for source in range(1, world_size):
        recv_starts[source] = recv_starts[source - 1] + recv_sizes[source - 1]
    restore_spans: list[Span] = []
    expected_output = 0
    for output_start, sender, sender_offset, size in restore_routes:
        if output_start != expected_output:
            raise ValueError(
                "Vision embeddings do not cover the local text interval: "
                f"expected offset {expected_output}, got {output_start}"
            )
        restore_spans.append((recv_starts[sender] + sender_offset, size))
        expected_output += size
    if expected_output != owners[rank].count:
        raise ValueError(
            "Vision embeddings do not cover the local text interval: "
            f"restored {expected_output}, expected {owners[rank].count}"
        )

    return _EmbeddingTransfer(
        send_spans=tuple(span for spans in send_by_rank for span in spans),
        input_splits=tuple(sum(size for _, size in spans) for spans in send_by_rank),
        output_splits=tuple(recv_sizes),
        restore_spans=tuple(restore_spans),
        sentinel_span=(recv_starts[rank], 1),
        needs_exchange=needs_exchange,
    )


def build_dispatch_plan(
    grids: Sequence[tuple[int, int, int, int]],
    owners: Sequence[Owner],
    rank_to_node: Sequence[int],
    merge_size: int,
    cost_fn: Callable[[int], int],
    balancer: Callable[[Sequence[VisionTask], Sequence[int]], list[int]],
    rank: int,
) -> VisionDispatchPlan:
    world_size = len(rank_to_node)
    owners_by_source = _group_owners(owners, world_size)
    images, images_by_source = _build_images(
        grids,
        rank_to_node,
        merge_size,
        cost_fn,
        balancer,
    )
    image_transfer = _build_image_transfer(images, world_size, rank, merge_size)
    embedding_transfer = _build_embedding_transfer(
        images,
        images_by_source,
        owners_by_source,
        image_transfer,
        owners,
        rank,
    )

    return VisionDispatchPlan(
        image_send_spans=image_transfer.send_spans,
        image_input_splits=image_transfer.input_splits,
        image_output_splits=image_transfer.output_splits,
        local_grids=image_transfer.local_grids,
        images_need_exchange=image_transfer.needs_exchange,
        embedding_send_spans=embedding_transfer.send_spans,
        embedding_input_splits=embedding_transfer.input_splits,
        embedding_output_splits=embedding_transfer.output_splits,
        restore_spans=embedding_transfer.restore_spans,
        sentinel_span=embedding_transfer.sentinel_span,
        embeddings_need_exchange=embedding_transfer.needs_exchange,
        expected_embedding_count=image_transfer.expected_embedding_count,
    )
