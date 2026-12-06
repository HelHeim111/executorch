import torch

from executorch.exir.dialects._ops import ops
from torch.export import ExportedProgram
from torch.export.graph_signature import InputKind
from torch.fx import Node


def get_tensor_type(node: Node) -> str:
    """Convert Edge IR tensor metadata to an MLIR tensor type."""

    tensor = node.meta.get("val")

    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{node.name}: missing tensor metadata")

    if tensor.dtype != torch.float32:
        raise ValueError(f"{node.name}: unsupported data type")

    if tensor.ndim != 2:
        raise ValueError(f"{node.name}: unsupported tensor rank")

    if not all(type(dim) is int for dim in tensor.shape):
        raise ValueError(f"{node.name}: dynamic shapes unsupported")

    dimensions = "x".join(str(dim) for dim in tensor.shape)

    return f"tensor<{dimensions}xf32>"


def translate_to_mlir(program: ExportedProgram) -> str:
    """Translate a single matrix multiplication into MLIR."""

    nodes = list(program.graph_module.graph.nodes)

    if len(nodes) != 4:
        raise ValueError("Expected a single matrix multiplication")

    a, b, mm, output = nodes

    if a.op != "placeholder" or b.op != "placeholder":
        raise ValueError("Expected two input tensors")

    if any(
        spec.kind != InputKind.USER_INPUT
        for spec in program.graph_signature.input_specs
    ):
        raise ValueError("Parameters and buffers are not supported yet")

    if mm.op != "call_function" or mm.target != ops.edge.aten.mm.default:
        raise ValueError("Unsupported operation")

    if mm.args != (a, b) or mm.kwargs:
        raise ValueError("Unsupported matrix multiplication arguments")

    if output.op != "output":
        raise ValueError("Expected an output node")

    returned_values = output.args[0]

    if not isinstance(returned_values, (tuple, list)) or tuple(returned_values) != (
        mm,
    ):
        raise ValueError("Unsupported output")

    a_type = get_tensor_type(a)
    b_type = get_tensor_type(b)
    result_type = get_tensor_type(mm)

    return f"""module @iree_delegate {{
  func.func @main(
      %a: {a_type},
      %b: {b_type}
  ) -> {result_type} {{
    %zero = arith.constant 0.0 : f32

    %empty = tensor.empty() : {result_type}

    %init = linalg.fill
        ins(%zero : f32)
        outs(%empty : {result_type}) -> {result_type}

    %result = linalg.matmul
        ins(%a, %b : {a_type}, {b_type})
        outs(%init : {result_type}) -> {result_type}

    return %result : {result_type}
  }}
}}
"""
