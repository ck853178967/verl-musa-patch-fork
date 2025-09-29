set -x

if [ "$#" -lt 2 ]; then
    echo "Usage: run_qwen_05_sp2.sh <nproc_per_node> <save_path> [other_configs...]"
    exit 1
fi

export OMP_NUM_THREADS=4
export MUSA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7'
export MUSA_EXECUTION_TIMEOUT=3200000
export ACCELERATOR_BACKEND="musa"
export MCCL_PROTOS=2
export MCCL_CHECK_POINTERS=0
export CUDA_DEVICE_MAX_CONNECTIONS=1

export ACCELERATE_USE_FSDP=1
export FSDP_CPU_RAM_EFFICIENT_LOADING=1

export MUSA_PATCH_PATH=/data/kechun/verl_pro/verl-musa-patch

nproc_per_node=$1
save_path=$2

# Shift the arguments so $@ refers to the rest
shift 2

SCRIPT_PATH=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT_PATH")
CONFIG_PATH="${SCRIPT_DIR}/config"

torchrun --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
     -m verl.trainer.fsdp_sft_trainer --config-path="$CONFIG_PATH" \
    --config-name='sft_trainer.yaml' \
    data.train_files=/data/kechun/verl_pro/gsm8k/train.parquet \
    data.val_files=/data/kechun/verl_pro/gsm8k/test.parquet \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.max_length=8192 \
    data.micro_batch_size_per_gpu=1 \
    optim.lr=1e-4 \
    data.prompt_dict_keys=['question'] \
    +data.response_dict_keys=['answer'] \
    data.micro_batch_size_per_gpu=1 \
    model.partial_pretrain=/data/kechun/verl_pro/verl-musa-patch/examples/models/Qwen2___5-7B-Instruct \
    model.strategy=fsdp\
    trainer.default_local_dir=$save_path \
    trainer.project_name=gsm8k-sft \
    trainer.experiment_name=gsm8k-sft-qwen-2.5-0.5b-instruct-sp2 \
    trainer.logger=['console'] \
    trainer.total_training_steps=20 \
    trainer.default_hdfs_dir=null $@ \
    ulysses_sequence_parallel_size=2 \
    use_remove_padding=True
