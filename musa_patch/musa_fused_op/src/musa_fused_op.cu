#include "musa_fused_op.cuh"
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <iostream>

#define MASK_SHFL_128 ((~(128 - 1)) & 0x7f) << 7 | (128 - 1)
#define CEIL_DIV(a, b) ((a + b - 1) / (b))

template <typename T, int THREAD_NUM>
__global__ void calculate_predicted_logits_kernel(
    float *predicted_logits, float *sum_exp_logits, float *exp_logits,
    const T *vocab_parallel_logits, const int64_t *target, const T *logits_max,
    int vocab_start_index, int vocab_end_index, int token_num, int vocab_size) {

  const int tid = threadIdx.x;
  const int bidx = blockIdx.x;
  constexpr int vlen = 16 / sizeof(T);
  typedef float vector_float __attribute__((vector_size(vlen * 4)));
  // typedef T vector_t __attribute__((vector_size(16)));
  using vector_t = float4;
  const int token_offset = bidx * vocab_size;
  float token_logits_max = float(logits_max[bidx]);
  int64_t token_target = target[bidx] - vocab_start_index;
  vector_t src_reg;
  vector_float exp_res;
  vector_float sub_res;
  float sum = 0.f;
  __shared__ float smem[THREAD_NUM];
  for (int idx = tid * vlen; idx < vocab_size; idx += blockDim.x * vlen) {
    src_reg = *((vector_t *)(vocab_parallel_logits + token_offset + idx));
#pragma unroll
    for (int i = 0; i < vlen; i++) {
      sub_res[i] = float(((T *)&src_reg)[i]) - token_logits_max;
      exp_res[i] = __expf(sub_res[i]);
      sum += exp_res[i];
      if (idx + i == token_target) {
        predicted_logits[bidx] = sub_res[i];
      }
    }
    *((vector_float *)(exp_logits + token_offset + idx)) = exp_res;
  }
#pragma unroll
  for (int idx = THREAD_NUM / 2; idx > 16; idx /= 2) {
    if (tid >= idx && tid < 2 * idx) {
      smem[tid] = sum;
    }
    __syncthreads();
    sum += smem[tid + idx];
  }
#pragma unroll
  for (int idx = 16; idx > 0; idx /= 2) {
    int shfl_down =
        (__musa_shfl_down_sync_i32(*((int *)(&sum)), idx, MASK_SHFL_128));
    sum += *((float *)(&shfl_down));
  }
  if (tid == 0) {
    sum_exp_logits[bidx] = sum;
  }
}

// log(x) - y
__global__ void log_sub(float *z, const float *x, const float *y, int num) {
  int idx = threadIdx.x + blockIdx.x * blockDim.x;
  for (; idx < (num >> 2); idx += blockDim.x * gridDim.x) {
    float4 load_x = ((const float4 *)x)[idx];
    float4 load_y = ((const float4 *)y)[idx];
    load_x.x = __logf(load_x.x) - load_y.x;
    load_x.y = __logf(load_x.y) - load_y.y;
    load_x.z = __logf(load_x.z) - load_y.z;
    load_x.w = __logf(load_x.w) - load_y.w;
    ((float4 *)z)[idx] = load_x;
  }
  idx *= 4;
  while (idx < num) {
    z[idx] = __logf(x[idx]) - __logf(y[idx]);
    idx++;
  }
}

template <typename T>
__global__ void cross_entropy_bwd_kernel(T *grad_input, float *softmax,
                                         float *grad_output, int64_t *target,
                                         int vocab_start_index,
                                         int vocab_end_index) {
  // grad_input[target] -= 1 if vocab_start_index < idx < vocab_end_index
  // grad_input *= grad_output
  // grad_output = [token_num, 1]
  // grad_input = [token_num, vocab_size]
  constexpr int vlen = 16 / sizeof(T);
  typedef float vector_t __attribute__((vector_size(16)));
  typedef float vector_float __attribute__((vector_size(vlen * 4)));

  int idx = threadIdx.x * vlen;
  int vocab_size = vocab_end_index - vocab_start_index;
  int token_offset = blockIdx.x * vocab_size;

  float grad_output_val = grad_output[blockIdx.x];
  int64_t target_val = target[blockIdx.x] - vocab_start_index;
  vector_t dst_reg;
  for (; idx < vocab_size; idx += blockDim.x * vlen) {
    vector_float src = *((vector_float *)(softmax + token_offset + idx));
#pragma unroll
    for (int i = 0; i < vlen; i++) {
      int vocab_idx = idx + i;
      if (vocab_idx == target_val) {
        src[i] -= 1.f;
      }
      ((T*)(&dst_reg))[i] = T(src[i] * grad_output_val);
    }
    *((vector_t *)(grad_input + token_offset + idx)) = dst_reg;
    // asm("DMA.ST.B128 %0, %1, _, 16, 1, 1, chrnt=l2_l3, slc=new, persist=0, stride_add_first=0"
    //    :: "R"(dst_reg), "R"(grad_input + token_offset + idx));
  }
}

void call_calculate_predicted_logits(
    float *predicted_logits, float *sum_exp_logits, float *exp_logits,
    const void *vocab_parallel_logits, const int64_t *target,
    const void *logits_max, int vocab_start_index, int vocab_end_index,
    int token_num, int vocab_size, DataType dtype) {
  switch (dtype) {
  case DataType::FLOAT:
    calculate_predicted_logits_kernel<float, 256><<<token_num, 256>>>(
        predicted_logits, sum_exp_logits, exp_logits,
        static_cast<const float *>(vocab_parallel_logits), target,
        static_cast<const float *>(logits_max), vocab_start_index,
        vocab_end_index, token_num, vocab_size);
    break;
  case DataType::HALF:
    calculate_predicted_logits_kernel<_Float16, 256><<<token_num, 256>>>(
        predicted_logits, sum_exp_logits, exp_logits,
        static_cast<const _Float16 *>(vocab_parallel_logits), target,
        static_cast<const _Float16 *>(logits_max), vocab_start_index,
        vocab_end_index, token_num, vocab_size);
    break;
  case DataType::BFLOAT16:
    calculate_predicted_logits_kernel<__mt_bfloat16, 256><<<token_num, 256>>>(
        predicted_logits, sum_exp_logits, exp_logits,
        static_cast<const __mt_bfloat16 *>(vocab_parallel_logits), target,
        static_cast<const __mt_bfloat16 *>(logits_max), vocab_start_index,
        vocab_end_index, token_num, vocab_size);
    break;
  default:
    std::abort();
  }
}

void call_log_sub(float *z, const float *x, const float *y, int num) {
  log_sub<<<num / 1024, 256>>>(z, x, y, num);
}

void call_cross_entropy_bwd(void *grad_input, float *softmax,
                            float *grad_output, int64_t *target,
                            int vocab_start_index, int vocab_end_index,
                            int token_num, DataType dtype) {
  switch (dtype) {
  case DataType::FLOAT:
    cross_entropy_bwd_kernel<float><<<token_num, 1024>>>(
        static_cast<float *>(grad_input), softmax, grad_output, target,
        vocab_start_index, vocab_end_index);
    break;
  case DataType::HALF:
    cross_entropy_bwd_kernel<_Float16><<<token_num, 512>>>(
        static_cast<_Float16 *>(grad_input), softmax, grad_output, target,
        vocab_start_index, vocab_end_index);
    break;
  case DataType::BFLOAT16:
    cross_entropy_bwd_kernel<__mt_bfloat16><<<token_num, 512>>>(
        static_cast<__mt_bfloat16 *>(grad_input), softmax, grad_output, target,
        vocab_start_index, vocab_end_index);
    break;
  default:
    std::abort();
  }
}

template <typename T>
struct atomicOutType {
  using type = T;
};

template <>
struct atomicOutType<__half> {
  using type = __half2;
};

template <>
struct atomicOutType<__mt_bfloat16> {
  using type = __mt_bfloat162;
};

template <typename T, typename R>
struct atomicInType {
  using type = R;
};

template<>
struct atomicInType<__half, __half> {
  using type = __half2;
};

template<>
struct atomicInType<__half, __mt_bfloat16> {
  using type = __mt_bfloat162;
};

template<>
struct atomicInType<__mt_bfloat16, __half> {
  using type = __half2;
};

template<>
struct atomicInType<__mt_bfloat16, __mt_bfloat16> {
  using type = __mt_bfloat162;
};
template<typename scalar_t, int vec_size>
struct alignas(sizeof(scalar_t) * vec_size) aligned_vector {
  scalar_t val[vec_size];
};

template <typename scalar_out_t, typename scalar_in_t, typename index_t>
__global__ void fused_embedding_bwd_kernel(
    scalar_out_t *grad_weight,
    scalar_in_t *grad,
    index_t *idx,
    const int num_indices,
    const int tbl_h,
    const int tbl_w,
    const int padding_idx) {

  constexpr int vlen = sizeof(float4) / sizeof(scalar_in_t);
  using vector_t = aligned_vector<scalar_in_t, vlen>;
  using vector_out_t = aligned_vector<scalar_out_t, vlen>;

  typedef typename atomicOutType<scalar_out_t>::type atomic_out_type;
  typedef typename atomicInType<scalar_out_t, scalar_in_t>::type atomic_in_type;

  constexpr int atomict_vlen = sizeof(scalar_out_t) == 2 ? 2 : 1;

  for (int idx_y = threadIdx.y + blockDim.y * blockIdx.x; idx_y < num_indices;
       idx_y += blockDim.y * gridDim.x) {
    index_t token_id = idx[idx_y];
    int64_t base_load_offset = idx_y * tbl_w;
    int64_t base_store_offset = token_id * tbl_w;
    bool valid = (token_id >= 0 && token_id < tbl_h && token_id != padding_idx);
    if (valid) {
      int idx_x = threadIdx.x * vlen;
      for (; idx_x + vlen - 1 < tbl_w; idx_x += blockDim.x * vlen) {
        vector_t grad_load = *((vector_t*)(grad + base_load_offset + idx_x));
#pragma unroll
        for (int i = 0; i < vlen / atomict_vlen; i += 1) {
          atomic_out_type to_add = (atomic_out_type)(*((atomic_in_type *)(&grad_load) + i));
          atomicAdd(
              (atomic_out_type*)(grad_weight + base_store_offset + idx_x) + i, to_add);
        }
      }

        // vlen can be 2, 4, 8
      idx_x =
          (tbl_w & (uint32_t(0xffffffff) - uint32_t(vlen - 1))) + threadIdx.x;
      if (idx_x < tbl_w) {
        scalar_out_t grad_load = (scalar_out_t)*(grad + base_load_offset + idx_x);
        atomicAdd(
            grad_weight + base_store_offset + idx_x, grad_load);
      }
    }
  }
}

void call_embedding_bwd(
  void* grad_weight,
  void* grad,
  void* idx,
  const int64_t num_indices,
  const int tbl_h,
  const int tbl_w,
  const int64_t padding_idx,
  DataType output_type,
  DataType input_type,
  DataType idx_type) {

  const int wrap_size = 32;
  dim3 block(wrap_size / 2, 8, 1);
  dim3 grid(CEIL_DIV(num_indices, 8), 1, 1);
#define DISPATCH_KERNEL(OUT_TYPE, IN_TYPE)                             \
  switch (idx_type) {                                                  \
  case INT:                                                            \
    fused_embedding_bwd_kernel<OUT_TYPE, IN_TYPE, int>                 \
      <<<grid, block>>> (                                              \
      static_cast<OUT_TYPE *>(grad_weight),                            \
      static_cast<IN_TYPE *>(grad),                                    \
      static_cast<int *>(idx),                                         \
      static_cast<int>(num_indices),                                   \
      static_cast<int>(tbl_h),                                         \
      static_cast<int>(tbl_w),                                         \
      static_cast<int>(padding_idx)                                    \
    );                                                                 \
    break;                                                             \
  case INT64:                                                          \
    fused_embedding_bwd_kernel<OUT_TYPE, IN_TYPE, int64_t>             \
      <<<grid, block>>> (                                              \
      static_cast<OUT_TYPE *>(grad_weight),                            \
      static_cast<IN_TYPE *>(grad),                                    \
      static_cast<int64_t *>(idx),                                     \
      static_cast<int>(num_indices),                                   \
      static_cast<int>(tbl_h),                                         \
      static_cast<int>(tbl_w),                                         \
      static_cast<int>(padding_idx)                                    \
    );                                                                 \
    break;                                                             \
  default:                                                             \
    std::abort();                                                      \
  }

  if (output_type == FLOAT) {
    switch (input_type) {
    case HALF:
      DISPATCH_KERNEL(float, __half);
      break;
    case FLOAT:
      DISPATCH_KERNEL(float, float);
      break;
    case BFLOAT16:
      DISPATCH_KERNEL(float, __mt_bfloat16);
      break;
    default:
      std::abort();
    }
  } else if (output_type == HALF && input_type == HALF){
    DISPATCH_KERNEL(__half, __half);
  } else if (output_type == BFLOAT16 && input_type == BFLOAT16){
    DISPATCH_KERNEL(__mt_bfloat16, __mt_bfloat16);
  } else {
    std::abort();
  }

#undef DISPATCH_KERNEL
}
