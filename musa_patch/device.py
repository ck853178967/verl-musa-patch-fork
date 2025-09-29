
from verl.utils.device import is_cuda_available,is_npu_available

def get_device_name() -> str:
    """Function that gets the torch.device based on the current machine.
    This currently only supports CPU, CUDA, NPU.
    Returns:
        device
    """
    if is_cuda_available:
        device = "cuda"
    elif is_npu_available:
        device = "npu"
    else:
        device = "musa"
    return device

def get_mccl_backend() -> str:
    """Return nccl backend type based on the device type.
    Returns:
        nccl backend type string.
    """
    if is_cuda_available:
        return "nccl"
    elif is_npu_available:
        return "hccl"
    else:
        return "mccl"
        #raise RuntimeError(f"No available nccl backend found on device type {get_device_name()}.")

import verl.utils.device
verl.utils.device.get_device_name = get_device_name
verl.utils.device.get_nccl_backend = get_mccl_backend

print('verl.utils.device.get_nccl_backend',verl.utils.device.get_nccl_backend)