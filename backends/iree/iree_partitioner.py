import torch

from executorch.exir.backend.partitioner import (
    DelegationSpec,
    Partitioner,
    PartitionResult,
)
from executorch.exir.dialects._ops import ops
from torch.export import ExportedProgram
from torch.fx import Node


class IreePartitioner(Partitioner):

    def __init__(self):
        self.delegation_spec = DelegationSpec("IreeBackend", [])

    @staticmethod
    def is_supported(node: Node) -> bool:
        if node.op != "call_function":
            return False

        if node.target != ops.edge.aten.mm.default:
            return False

        if len(node.args) != 2 or node.kwargs:
            return False

        for arg in node.args:
            if not isinstance(arg, Node):
                return False

            tensor = arg.meta.get("val")

            if not isinstance(tensor, torch.Tensor):
                return False

            if tensor.dtype != torch.float32:
                return False

            if tensor.ndim != 2:
                return False

            if not all(type(dim) is int for dim in tensor.shape):
                return False

        return True

    def partition(self, edge_program: ExportedProgram) -> PartitionResult:

        partition_tags = {}

        for node in edge_program.graph_module.graph.nodes:
            if self.is_supported(node):
                tag = f"iree_{node.name}"

                node.meta["delegation_tag"] = tag
                partition_tags[tag] = self.delegation_spec

        return PartitionResult(
            tagged_exported_program=edge_program,
            partition_tags=partition_tags,
        )
