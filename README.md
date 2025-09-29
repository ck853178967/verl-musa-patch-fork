# Getting Started
if we build from daily ddk and docker, we need to install vllm_musa and verl. For (megatron)musa_patch, we also can git clone https://gitee.com/MooreThreadsNDA/megatron-lm-musa-patch and set musa_patch path in training scripts.

Install vllm_musa

```
git clone -b fix/mp33_qwen3 https://sh-code.mthreads.com/mcc-ai-serving/vllm_musa.git
cd vllm_musa
bash install.sh
```

Install verl:
```
# in verl-musa-patch 
git clone https://github.com/volcengine/verl.git
cd verl
git checkout 45b4ce910a091ec86d0f4a4062bb58c
git apply  ../verl_patch/musa_45b4ce910a091ec86d0f4a4062bb58c36294ba7e.patch
pip install -e .
```

Run the following scripts in examples to start training

```
#dense
bash run_qwen2-7b_math_megatron.sh 

#qwen3-moe
bash run_qwen3moe-30b_megatron.sh

```