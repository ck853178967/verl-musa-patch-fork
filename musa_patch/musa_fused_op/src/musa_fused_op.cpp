/* Copyright @2020-2023 Moore Threads Technology Co., Ltd("Moore Threads"). All
 * rights reserved.
 *
 * This software ("this software and its documentations" or "the software") is
 * protected by Copyright and the information contained herein is confidential.
 *
 * The software contained herein is PROPRIETARY to Moore Threads and is being
 * provided under the terms and conditions of a form of Moore Threads software
 * license agreement by and between Moore Threads and Licensee ("License
 * Agreement") or electronically accepted by Licensee. Notwithstanding any
 * terms or conditions to the contrary in the License Agreement, copy or
 * disclosure of the software to any third party without the express written
 * consent of Moore Threads is prohibited.
 *
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE LICENSE
 * AGREEMENT, MOORE THREDS MAKES NO REPRESENTATION ABOUT ANY WARRANTIES,
 * INCLUDING BUT NOT LIMITED TO THE SUITABILITY OF THE SOFTWARE FOR ANY
 * PURPOSE. IT IS PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF
 * ANY KIND. MOORE THREDS DISCLAIMS ALL WARRANTIES WITH REGARD TO THE
 * SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
 * NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, IN NO EVENT SHALL MOORE THREDS BE LIABLE FOR ANY
 * SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
 * DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
 * ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THE SOFTWARE.
 */

#include "torch_musa/csrc/core/MUSAStream.h"
#include <torch/extension.h>

#include "mudnn.h"
#include "musa_fused_op.cuh"
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <vector>

namespace ops {

DataType get_dtype(at::ScalarType dtype) {
  switch (dtype) {
  case at::ScalarType::Float:
    return DataType::FLOAT;
  case at::ScalarType::Half:
    return DataType::HALF;
  case at::ScalarType::BFloat16:
    return DataType::BFLOAT16;
  case at::ScalarType::Int:
    return DataType::INT;
  case at::ScalarType::Long:
    return DataType::INT64;
  default:
    std::abort();
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
calculate_predicted_logits(const torch::Tensor &vocab_parallel_logits,
                           const torch::Tensor &target,
                           const torch::Tensor &logits_max,
                           int vocab_start_index, int vocab_end_index) {
  int vocab_size = vocab_parallel_logits.size(2);
  int seq_len = vocab_parallel_logits.size(0);
  int batch_size = vocab_parallel_logits.size(1);
  int token_num = vocab_parallel_logits.size(0) * vocab_parallel_logits.size(1);
  auto act_options = vocab_parallel_logits.options();

  torch::Tensor predicted_logits = torch::empty(
      {seq_len, batch_size}, act_options.dtype(at::ScalarType::Float),
      at::MemoryFormat::Contiguous);
  torch::Tensor sum_exp_logits = torch::empty(
      {seq_len, batch_size}, act_options.dtype(at::ScalarType::Float),
      at::MemoryFormat::Contiguous);
  torch::Tensor exp_logits = torch::empty(
      vocab_parallel_logits.sizes(), act_options.dtype(at::ScalarType::Float),
      at::MemoryFormat::Contiguous);
  call_calculate_predicted_logits(
      static_cast<float *>(predicted_logits.data_ptr()),
      static_cast<float *>(sum_exp_logits.data_ptr()),
      static_cast<float *>(exp_logits.data_ptr()),
      static_cast<const void *>(vocab_parallel_logits.data_ptr()),
      static_cast<const int64_t *>(target.data_ptr()),
      static_cast<void *>(logits_max.data_ptr()), vocab_start_index,
      vocab_end_index, token_num, vocab_size,
      get_dtype(vocab_parallel_logits.scalar_type()));
  return std::make_tuple(predicted_logits, sum_exp_logits, exp_logits);
}

// y = log(x) - y
torch::Tensor log_sub(torch::Tensor &x, const torch::Tensor &y) {
  call_log_sub(static_cast<float *>(y.data_ptr()),
               static_cast<const float *>(x.data_ptr()),
               static_cast<const float *>(y.data_ptr()), x.numel());
  return y;
}

torch::Tensor cross_entropy_bwd_no_smothing(const torch::Tensor &softmax,
                                            const torch::Tensor &grad_output,
                                            const torch::Tensor &target,
                                            const torch::Tensor &dtype_tensor,
                                            int vocab_start_index,
                                            int vocab_end_index) {
  auto act_options = softmax.options();
  torch::Tensor grad_input = torch::empty(
      softmax.sizes(), act_options.dtype(dtype_tensor.scalar_type()),
      at::MemoryFormat::Contiguous);
  call_cross_entropy_bwd(
      grad_input.data_ptr(), static_cast<float *>(softmax.data_ptr()),
      static_cast<float *>(grad_output.data_ptr()),
      static_cast<int64_t *>(target.data_ptr()), vocab_start_index,
      vocab_end_index, grad_input.size(0) * grad_input.size(1),
      get_dtype(dtype_tensor.scalar_type()));
  return grad_input;
}

torch::Tensor embedding_bwd(const torch::Tensor &grad_output,
                            const torch::Tensor &indices,
                            const torch::Tensor &grad_weight,
                            int64_t padding_idx) {
  if (grad_output.size(-1) != grad_weight.size(-1)) {
    std::abort();
  }
  int tbl_w = grad_output.size(-1);
  call_embedding_bwd(
      grad_weight.data_ptr(), grad_output.data_ptr(), indices.data_ptr(),
      static_cast<int64_t>(indices.numel()),
      static_cast<int>(grad_weight.size(0)), static_cast<int>(tbl_w),
      static_cast<int64_t>(padding_idx), get_dtype(grad_weight.scalar_type()),
      get_dtype(grad_output.scalar_type()), get_dtype(indices.scalar_type()));

  return grad_weight;
}

} // namespace ops

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("calculate_predicted_logits", &ops::calculate_predicted_logits,
        "calculate_predicted_logits");
  m.def("log_sub", &ops::log_sub);
  m.def("cross_entropy_bwd_no_smothing", &ops::cross_entropy_bwd_no_smothing);
  m.def("embedding_bwd", &ops::embedding_bwd, "embedding_bwd");
}
