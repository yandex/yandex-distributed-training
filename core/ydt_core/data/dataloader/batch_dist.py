from typing import Any, TypeGuard, cast

import torch
from torch.utils._pytree import PyTree, TreeSpec, tree_flatten, tree_unflatten

from ydt_core.device import device_type

__all__ = [
    "broadcast_pytree",
    "scatter_pytree_list",
]


def _is_device_tensor(node: Any) -> TypeGuard[torch.Tensor]:
    return (
        isinstance(node, torch.Tensor)
        and node.device.type == device_type
        and device_type != "cpu"
    )


def _wait_distributed_ops(ops: list[torch.distributed.P2POp]) -> None:
    if not ops:
        return
    for work in torch.distributed.batch_isend_irecv(ops):
        work.wait()


def broadcast_pytree[PyTreeT: PyTree](
    tree: PyTreeT | None, group: torch.distributed.ProcessGroup
) -> PyTreeT:
    if group.rank() == 0:
        assert tree is not None
        flat_tree, spec = tree_flatten(tree)
        device_tensor_mask: list[bool] = [_is_device_tensor(node) for node in flat_tree]
        object_nodes: list[Any] = [
            node for node in flat_tree if not _is_device_tensor(node)
        ]
        device_tensor_metadata: list[tuple[torch.Size, torch.dtype]] = [
            (node.shape, node.dtype) for node in flat_tree if _is_device_tensor(node)
        ]
        object_list: list[
            tuple[TreeSpec, list[bool], list[Any], list[tuple[torch.Size, torch.dtype]]]
            | None
        ] = [(spec, device_tensor_mask, object_nodes, device_tensor_metadata)]
    else:
        object_list = [None]
    torch.distributed.broadcast_object_list(object_list, group=group, group_src=0)
    (
        (
            spec,
            device_tensor_mask,
            object_nodes,
            device_tensor_metadata,
        ),
    ) = cast(
        "list[tuple[TreeSpec, list[bool], list[Any], list[tuple[torch.Size, torch.dtype]]]]",
        object_list,
    )
    if group.rank() == 0:
        device_tensors = [node for node in flat_tree if _is_device_tensor(node)]
    else:
        device_tensors = [
            torch.empty(shape, dtype=dtype, device=device_type)
            for shape, dtype in device_tensor_metadata
        ]
    distributed_ops: list[torch.distributed.P2POp] = []
    for tensor in device_tensors:
        if group.rank() == 0:
            distributed_ops.extend(
                torch.distributed.P2POp(
                    torch.distributed.isend,
                    tensor,
                    group=group,
                    group_peer=dst_rank,
                )
                for dst_rank in range(1, group.size())
            )
        else:
            distributed_ops.append(
                torch.distributed.P2POp(
                    torch.distributed.irecv,
                    tensor,
                    group=group,
                    group_peer=0,
                )
            )
    _wait_distributed_ops(distributed_ops)
    flat_tree = []
    device_tensor_idx = object_node_idx = 0
    for is_device_tensor in device_tensor_mask:
        if is_device_tensor:
            flat_tree.append(device_tensors[device_tensor_idx])
            device_tensor_idx += 1
        else:
            flat_tree.append(object_nodes[object_node_idx])
            object_node_idx += 1
    return cast("PyTreeT", tree_unflatten(flat_tree, spec))


def scatter_pytree_list[PyTreeT: PyTree](
    tree_list: list[PyTreeT] | None, group: torch.distributed.ProcessGroup
) -> PyTreeT:
    if group.rank() == 0:
        assert tree_list is not None
        flat_trees, specs = tuple(
            zip(*(tree_flatten(tree) for tree in tree_list), strict=True)
        )
        device_tensor_masks: list[list[bool]] = [
            [_is_device_tensor(node) for node in flat_tree] for flat_tree in flat_trees
        ]
        object_node_lists: list[list[Any]] = [
            [node for node in flat_tree if not _is_device_tensor(node)]
            for flat_tree in flat_trees
        ]
        device_tensor_metadata_lists: list[list[tuple[torch.Size, torch.dtype]]] = [
            [(node.shape, node.dtype) for node in flat_tree if _is_device_tensor(node)]
            for flat_tree in flat_trees
        ]
        object_input_list: (
            list[
                tuple[
                    TreeSpec,
                    list[bool],
                    list[Any],
                    list[tuple[torch.Size, torch.dtype]],
                ]
            ]
            | None
        ) = list(
            map(
                tuple,
                zip(
                    specs,
                    device_tensor_masks,
                    object_node_lists,
                    device_tensor_metadata_lists,
                    strict=True,
                ),
            )
        )

    else:
        object_input_list = None
    object_output_list: list[
        tuple[
            TreeSpec,
            list[bool],
            list[Any],
            list[tuple[torch.Size, torch.dtype]],
        ]
        | None
    ] = [None]
    torch.distributed.scatter_object_list(
        object_output_list,
        scatter_object_input_list=object_input_list,
        group=group,
        group_src=0,
    )
    ((spec, device_tensor_mask, object_nodes, device_tensor_metadata),) = cast(
        "list[tuple[TreeSpec, list[bool], list[Any], list[tuple[torch.Size, torch.dtype]]]]",
        object_output_list,
    )
    if group.rank() == 0:
        device_tensor_scatter_lists: list[list[torch.Tensor] | None] = list(
            map(
                list,
                zip(
                    *(
                        (node for node in flat_tree if _is_device_tensor(node))
                        for flat_tree in flat_trees
                    ),
                    strict=True,
                ),
            )
        )
    else:
        device_tensor_scatter_lists = [None] * len(device_tensor_metadata)
    device_tensors = (
        [
            cast("list[torch.Tensor]", scatter_list)[0]
            for scatter_list in device_tensor_scatter_lists
        ]
        if group.rank() == 0
        else [
            torch.empty(shape, dtype=dtype, device=device_type)
            for shape, dtype in device_tensor_metadata
        ]
    )
    distributed_ops: list[torch.distributed.P2POp] = []
    for tensor, scatter_list in zip(
        device_tensors, device_tensor_scatter_lists, strict=True
    ):
        if group.rank() == 0:
            assert scatter_list is not None
            for dst_rank, input_tensor in enumerate(scatter_list[1:], start=1):
                distributed_ops.append(
                    torch.distributed.P2POp(
                        torch.distributed.isend,
                        input_tensor,
                        group=group,
                        group_peer=dst_rank,
                    )
                )
        else:
            distributed_ops.append(
                torch.distributed.P2POp(
                    torch.distributed.irecv,
                    tensor,
                    group=group,
                    group_peer=0,
                )
            )
    _wait_distributed_ops(distributed_ops)
    flat_tree = []
    device_tensor_idx = object_node_idx = 0
    for is_device_tensor in device_tensor_mask:
        if is_device_tensor:
            flat_tree.append(device_tensors[device_tensor_idx])
            device_tensor_idx += 1
        else:
            flat_tree.append(object_nodes[object_node_idx])
            object_node_idx += 1
    return cast("PyTreeT", tree_unflatten(flat_tree, spec))
