set -x

HF_MODEL_PATH=/data/models/Qwen/Qwen3-8B
# DIST_CKPT_PATH=/data/kechun/models/Qwen3-30B-A3B-Instruct-2507-clip-mcore

export MUSA_VISIBLE_DEVICES='4,5,6,7'
n_gpus_per_node=4

# train_files=/data/kun.cheng/musacode/data/RL-data/0912-deepscaler-data/train_rename.parquet
# test_files=/data/kun.cheng/musacode/data/RL-data/0912-deepscaler-data/aime_rename.parquet

train_files=/data/kun.cheng/musacode/ck-notes-and-src-codes/RL-code/verl-musa-patch/examples/data/dapo_train_16k.parquet
test_files=/data/kun.cheng/musacode/ck-notes-and-src-codes/RL-code/verl-musa-patch/examples/data/dapo_val_1k.parquet

export MUSA_PATCH_PATH=/data/kun.cheng/musacode/ck-notes-and-src-codes/RL-code/verl-musa-patch

VERL_PATCH='/data/kun.cheng/musacode/ck-notes-and-src-codes/RL-code/verl-musa-patch/verl'
export PYTHONPATH=${VERL_PATCH}:$PYTHONPATH

project_name='verl_grpo_example_gsm8k_math'
experiment_name='qwen3-8b-4k-0916'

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


SCRIPT_PATH=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT_PATH")
CONFIG_PATH="${SCRIPT_DIR}/config"


python3 -m verl.trainer.main_ppo --config-path="$CONFIG_PATH" \
    --config-name='ppo_trainer.yaml' \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=128 \
    data.val_batch_size=512 \
    data.max_prompt_length=1024 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$HF_MODEL_PATH \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.val_before_train=True \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${experiment_name} \
    trainer.n_gpus_per_node=${n_gpus_per_node} \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    trainer.total_epochs=5 $@

    # actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    # actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    # actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
