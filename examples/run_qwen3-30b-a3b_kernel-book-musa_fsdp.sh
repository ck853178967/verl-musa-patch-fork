set -x
# set -xeuo pipefail

# compilation envs
# CUDA_HOME PATH PYTORCH_NVCC_EXECUTABLE
# export TORCH_MUSA_ARCH_LIST="31"
# export MUSAARCHS="mp_31"
# NVCC_FLAGS CUPY_NVCC_GENERATE_CODE


# -------------- exp vars ---------------
project_name='verl_grpo_kernelbook_musa'
experiment_name='base-model-30b-a3b-rl-v0-120-nothinking-2k2k-1020-1'

adv_estimator=grpo

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

clip_ratio_low=0.2
clip_ratio_high=0.28

max_prompt_length=$((1024 * 2))
max_response_length=$((2048 * 1))
enable_overlong_buffer=False
overlong_buffer_len=$((1536 * 1))
overlong_penalty_factor=1.0

loss_agg_mode="token-mean"

train_prompt_bsz=16
n_resp_per_prompt=4
train_prompt_mini_bsz=16

# Algorithm
temperature=0.9
top_p=0.95
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout
val_top_p=0.7

# Performance Related Parameter
sp_size=1
use_dynamic_bsz=False  ## 
actor_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 2))
infer_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 3))
ref_offload=True
optim_offload=True
param_offload=True
gen_tp=2
fsdp_size=16

# Paths
# MODEL_PATH=/data/models/Qwen/Qwen3-Coder-30B-A3B-Instruct
# MODEL_PATH=/data/kun.cheng.39019/musacode/ckpts/cpt/v0-20250919-190859/checkpoint-400
MODEL_PATH=/data/data-32065/kun.cheng/musacode/RL-wksp/30b/checkpoints/verl_grpo_kernelbook_musa/cpt-v0-400-qwen3-30b-a3b-nothinking-4k-0923-1/global_step_120/actor_hf
# DIST_CKPT_PATH=/data/kechun/models/Qwen3-30B-A3B-Instruct-2507-clip-mcore

# train_files=/data/kun.cheng/musacode/data/RL-data/0912-deepscaler-data/train_rename.parquet
# test_files=/data/kun.cheng/musacode/data/RL-data/0912-deepscaler-data/aime_rename.parquet
# train_files=/data/kun.cheng/musacode/ck-notes-and-src-codes/RL-code/verl-musa-patch/examples/data/dapo_train_16k.parquet
# test_files=/data/kun.cheng/musacode/ck-notes-and-src-codes/RL-code/verl-musa-patch/examples/data/dapo_val_1k.parquet
train_files=/data/data-32065/kun.cheng/musacode/data/0920-rl-data-kernel-book-musa/train.parquet
test_files=/data/data-32065/kun.cheng/musacode/data/0920-rl-data-kernel-book-musa/val.parquet

# SCRIPT_PATH=$(readlink -f "$0") # just use .local path
# SCRIPT_DIR=$(dirname "$SCRIPT_PATH")
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
echo ${SCRIPT_DIR}
CONFIG_PATH="${SCRIPT_DIR}/config"
# CONFIG_PATH=/data/kun.cheng/musacode/ck-notes-and-src-codes/RL-code/verl-musa-patch/verl/recipe/dapo/config

# workspace_path=/data/kun.cheng.39019/musacode/RL-wksp/30b
workspace_path=${SCRIPT_DIR}
LOG_FILE=${workspace_path}/logs/${project_name}-${experiment_name}.log
touch ${LOG_FILE}

CKPTS_DIR=${workspace_path}/checkpoints/${project_name}/${experiment_name}
# mkdir -p ${CKPTS_DIR}

export MUSA_PATCH_PATH=/data/data-32065/kun.cheng/musacode/ck-notes-and-src-codes/RL-code/verl-musa-patch

VERL_PATCH='/data/data-32065/kun.cheng/musacode/ck-notes-and-src-codes/RL-code/verl-musa-patch/verl'
export PYTHONPATH=${VERL_PATCH}:${MUSA_PATCH_PATH}:${PYTHONPATH}

export TENSORBOARD_DIR="${workspace_path}/tensorboard_log/${project_name}/${experiment_name}" ##
# make local runtime_env.yaml
cp -f ${MUSA_PATCH_PATH}/examples/runtime_env.yaml ./
echo '' >> ./runtime_env.yaml
# sed -i "35c\  TENSORBOARD_DIR: ${TENSORBOARD_DIR}" ./runtime_env.yaml
echo "  TENSORBOARD_DIR: \"${TENSORBOARD_DIR}\"">> ./runtime_env.yaml

# -------------- musa vars ---------------
#python scripts/converter_hf_to_mcore.py --hf_model_path $HF_MODEL_PATH --output_path $DIST_CKPT_PATH
#python scripts/converter_hf_to_mcore.py --hf_model_path /data/kechun/Qwen3-4B-Thinking-2507 --output_path /data/kechun/Qwen3-4B-Thinking-2507-mcore

export CUDA_DEVICE_MAX_CONNECTIONS=1 # For megatron communication/computation overlapping
export OMP_NUM_THREADS=4

export MUSA_EXECUTION_TIMEOUT=3200000
export ACCELERATOR_BACKEND="musa"
export MCCL_PROTOS=2
export MCCL_CHECK_POINTERS=0

export ACCELERATE_USE_FSDP=1
export FSDP_CPU_RAM_EFFICIENT_LOADING=1
export VERL_LOGGING_LEVEL=INFO
export HYDRA_FULL_ERROR=1
#export MUSA_USERQ=1
# export MUSA_PATCH_PATH='/data/kun.cheng/musacode/ck-notes-and-src-codes/RL-code/verl-musa-patch'
#MEGATRON_PATH=../Megatron-LM
#export PYTHONPATH=${MEGATRON_PATH}:${PATCH_HOME}:$PYTHONPATH
export VLLM_USE_V1='0'

# -------------- run cmd ---------------


# ray
# export MUSA_VISIBLE_DEVICES='4,5,6,7'
# n_gpus_per_node=8
NNODES=${NNODES:-2}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

export MY_RAY_ADDRESS="http://127.0.0.1:8265"

# --runtime-env="${workspace_path}/runtime_env.yaml" \
#   --no-wait \
# -m verl.trainer.main_ppo \
# python -m debugpy --listen 0.0.0.0:5678 --wait-for-client \
ray job submit --address="${MY_RAY_ADDRESS}" \
  --runtime-env=./runtime_env.yaml \
  --  \
    python3 \
    ${VERL_PATCH}/verl/trainer/main_ppo.py \
    --config-path="$CONFIG_PATH" \
    --config-name='ppo_trainer.yaml' \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.prompt_key=prompt \
    data.truncation='error' \
    data.filter_overlong_prompts=True \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.train_batch_size=${train_prompt_bsz} \
    data.val_batch_size=${train_prompt_bsz} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${param_offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${optim_offload} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.60 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.ref.fsdp_config.param_offload=${ref_offload} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${sp_size} \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=${fsdp_size} \
    reward_model.reward_manager=dapo \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.log=False \
    +reward_model.reward_kwargs.max_resp_len=${max_response_length} \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${experiment_name}" \
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}" \
    trainer.nnodes="${NNODES}" \
    trainer.val_before_train=True \
    trainer.test_freq=20 \
    trainer.save_freq=20 \
    trainer.total_epochs=10 \
    trainer.total_training_steps=1000 \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.resume_mode=auto \
    trainer.log_val_generations=1 \
    2>&1 | tee "${LOG_FILE}" $@

    # --no-wait \  # for debug
    # data.train_batch_size=256 \  ## 
    # data.val_batch_size=512 \
    # data.max_prompt_length=1024 \  ## 
    # data.max_response_length=4096 \
    # data.filter_overlong_prompts=True \  ## 
    # actor_rollout_ref.model.path=$HF_MODEL_PATH \
    # actor_rollout_ref.actor.optim.lr=1e-6 \
    # actor_rollout_ref.model.use_remove_padding=False \  ## kechun:cannot use temp 
    # actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    # actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    # actor_rollout_ref.actor.use_kl_loss=True \
    # actor_rollout_ref.actor.kl_loss_coef=0.001 \
    # actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    # actor_rollout_ref.actor.entropy_coeff=0 \
    # actor_rollout_ref.model.enable_gradient_checkpointing=True \
    # actor_rollout_ref.actor.fsdp_config.param_offload=True \
    # actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    # actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    # actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    # actor_rollout_ref.rollout.name=vllm \
    # actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    # actor_rollout_ref.rollout.n=8 \
    # actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    # actor_rollout_ref.ref.fsdp_config.param_offload=True \
    # actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    # algorithm.use_kl_in_reward=False \
    # trainer.critic_warmup=0 \
    # trainer.val_before_train=True \
    # trainer.logger='["console","tensorboard"]' \
    # trainer.project_name=${project_name} \
    # trainer.experiment_name=${experiment_name} \
    # trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
    # trainer.nnodes=1 \
    # trainer.save_freq=20 \
    # trainer.test_freq=5 \
    # trainer.total_epochs=5 $@

    # actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    # actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    # actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    # data.truncation='error' \
    # actor_rollout_ref.model.use_remove_padding=True \  ## it's temp unavailable
