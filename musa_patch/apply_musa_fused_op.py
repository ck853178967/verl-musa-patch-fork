from .musa_fused_op import load
import torch
import torch_musa
from megatron.core.tensor_parallel.cross_entropy import *
from megatron.core.tensor_parallel.layers import *
load()
import musa_fused_ops


class _MUSAVocabParallelCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vocab_parallel_logits, target, label_smoothing=0.0):
        assert label_smoothing == 0
        logits_max = torch.max(vocab_parallel_logits, dim=-1)[0]
        torch.distributed.all_reduce(
            logits_max, op=torch.distributed.ReduceOp.MAX, group=get_tensor_model_parallel_group()
        )
        get_vocab_range = VocabUtility.vocab_range_from_per_partition_vocab_size
        partition_vocab_size = vocab_parallel_logits.size()[-1]
        rank = get_tensor_model_parallel_rank()
        world_size = get_tensor_model_parallel_world_size()
        vocab_start_index, vocab_end_index = get_vocab_range(partition_vocab_size, rank, world_size)
        predicted_logits, sum_exp_logits, exp_logits = \
            musa_fused_ops.calculate_predicted_logits(vocab_parallel_logits, 
                                                     target, logits_max, 
                                                     vocab_start_index, vocab_end_index)
        if world_size > 1:
            # All reduce is needed to get the chunks from other GPUs.
            torch.distributed.all_reduce(
                predicted_logits,
                op=torch.distributed.ReduceOp.SUM,
                group=get_tensor_model_parallel_group(),
            )

            torch.distributed.all_reduce(
                sum_exp_logits,
                op=torch.distributed.ReduceOp.SUM,
                group=get_tensor_model_parallel_group(),
            )
        
        # Loss = log(sum(exp(logits))) - predicted-logit.
        loss = musa_fused_ops.log_sub(sum_exp_logits, predicted_logits)
        # Normalize and optionally smooth logits
        exp_logits.div_(sum_exp_logits.unsqueeze(dim=-1))
        # vocab_size = exp_logits.size(-1)
        # ctx.label_smoothing, ctx.vocab_size = label_smoothing, vocab_size
        ctx.vocab_start_index, ctx.vocab_end_index, ctx.dtype = vocab_start_index, vocab_end_index, vocab_parallel_logits.dtype
        # Store softmax, target-mask and masked-target for backward pass.
        ctx.save_for_backward(exp_logits, target)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        softmax, target = ctx.saved_tensors
        vocab_start_index, vocab_end_index, dtype = ctx.vocab_start_index, ctx.vocab_end_index, ctx.dtype
        grad_input = musa_fused_ops.cross_entropy_bwd_no_smothing(
        softmax, grad_output, target, torch.empty((0, ), dtype=dtype), vocab_start_index, vocab_end_index)
        return grad_input, None, None

class musaEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weights):
        ctx.save_for_backward(input, weights)
        return torch.nn.functional.embedding(input, weights)

    @staticmethod
    def backward(ctx, grad_output):
        idxs, weights = ctx.saved_tensors
        musa_fused_ops.embedding_bwd(grad_output, idxs, weights.main_grad, -1)
        return None, None

def forward(self, input_):
    if self.tensor_model_parallel_size > 1:
        # Build the mask.
        input_mask = (input_ < self.vocab_start_index) | (input_ >= self.vocab_end_index)
        # Mask the input.
        masked_input = input_.clone() - self.vocab_start_index
        masked_input[input_mask] = 0
    else:
        masked_input = input_
    # Get the embeddings.
    if self.deterministic_mode:
        output_parallel = self.weight[masked_input]
    else:
        # F.embedding currently has a non-deterministic backward function
        # output_parallel = F.embedding(masked_input, self.weight)
        output_parallel = musaEmbedding.apply(masked_input, self.weight)
    # Mask the output embedding.
    if self.tensor_model_parallel_size > 1:
        output_parallel[input_mask, :] = 0.0

    if self.reduce_scatter_embeddings:
        # Data format change to avoid explicit tranposes : [b s h] --> [s b h].
        output_parallel = output_parallel.transpose(0, 1).contiguous()
        output = reduce_scatter_to_sequence_parallel_region(output_parallel)
    else:
        # Reduce across all the model parallel GPUs.
        output = reduce_from_tensor_model_parallel_region(output_parallel)
    return output

import megatron.core.tensor_parallel.cross_entropy
megatron.core.tensor_parallel.cross_entropy._VocabParallelCrossEntropy = _MUSAVocabParallelCrossEntropy
import megatron.core.tensor_parallel.layers
megatron.core.tensor_parallel.layers.VocabParallelEmbedding.forward = forward