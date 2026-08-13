import torch

def check_amd_rocm():
    print("ROCm CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Detected AMD GPU:", torch.cuda.get_device_name(0))
        # Simple GPU computation test
        tensor_a = torch.rand((2048, 2048)).cuda()
        tensor_b = tensor_a @ tensor_a.T
        print("AMD GPU calculation completed successfully.")

if __name__ == "__main__":
    check_amd_rocm()
