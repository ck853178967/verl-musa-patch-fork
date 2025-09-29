#pragma once
enum DataType {
  FLOAT,
  HALF,
  BFLOAT16,
  INT,
  INT64,
};

void call_calculate_predicted_logits(
    float *predicted_logits, float *sum_exp_logits, float *exp_logits,
    const void *vocab_parallel_logits, const int64_t *target,
    const void *logits_max, int vocab_start_index, int vocab_end_index,
    int token_num, int vocab_size, DataType dtype);

void call_log_sub(float *z, const float *x, const float *y, int num);

void call_cross_entropy_bwd(void *grad_input, float *softmax,
                            float *grad_output, int64_t *target,
                            int vocab_start_index, int vocab_end_index,
                            int token_num, DataType dtype);

void call_embedding_bwd(void* grad_weight,
                        void* grad,
                        void* idx,
                        const int64_t num_indices,
                        const int tbl_h,
                        const int tbl_w,
                        const int64_t padding_idx,
                        DataType output_type,
                        DataType input_type,
                        DataType idx_type
                        );
