from typing import List

import iree.compiler as ireec

from executorch.exir.backend.backend_details import (
    BackendDetails,
    CompileSpec,
    PreprocessResult,
)

from torch.export import ExportedProgram

from .iree_translator import translate_to_mlir


class IreeBackend(BackendDetails):

    @staticmethod
    def preprocess(
        edge_program: ExportedProgram,
        compile_specs: List[CompileSpec],
    ) -> PreprocessResult:

        if compile_specs:
            raise ValueError("Custom compile specs are not supported yet")

        # Translate the delegated Edge IR subgraph.
        mlir = translate_to_mlir(edge_program)

        # Compile the generated MLIR.
        compiled = ireec.tools.compile_str(
            mlir,
            target_backends=["llvm-cpu"],
            extra_args=[
                "--iree-llvmcpu-target-cpu=host",
            ],
        )

        # Return the compiled IREE payload to ExecuTorch.
        return PreprocessResult(
            processed_bytes=bytes(compiled),
        )
