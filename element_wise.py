import torch
import torch.nn as nn

try:
    from overrides import overrides
    from allennlp.modules.matrix_attention.matrix_attention import MatrixAttention
except ModuleNotFoundError:
    def overrides(func):
        return func

    class MatrixAttention(nn.Module):
        @classmethod
        def register(cls, _name):
            def decorator(subclass):
                return subclass
            return decorator


@MatrixAttention.register("ele_multiply")
class ElementWiseMatrixAttention(MatrixAttention):
    def __init__(self) -> None:
        super(ElementWiseMatrixAttention, self).__init__()

    @overrides
    def forward(self, matrix_1: torch.Tensor, matrix_2: torch.Tensor) -> torch.Tensor:
        tensor_1 = matrix_1
        tensor_2 = matrix_2
        result = torch.einsum('iaj,ibj->ijab', [tensor_1, tensor_2])
        return result
