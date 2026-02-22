import torch
from gpt_model import GPTModel, GPT_CONFIG_124M, GPT_CONFIG_MEDIUM, GPT_CONFIG_LARGE, GPT_CONFIG_XL

model = GPTModel(GPT_CONFIG_124M)

def num_params(model):
    return sum(p.numel() for p in model.parameters())

def memory_requirement_gb(model):
    total_params = num_params(model)
    total_size_bytes = total_params * 4
    total_size_mb = total_size_bytes / (1024 * 1024 * 1024)
    return total_size_mb

all_model_configs = { 
    'small': GPT_CONFIG_124M,
    'medium': GPT_CONFIG_MEDIUM,
    'large': GPT_CONFIG_LARGE,
    'xlarge': GPT_CONFIG_XL
}

for name, cfg in all_model_configs.items():
    model = GPTModel(cfg)
    print(f"{name}"
          f"\n\tNumber of parameters: {num_params(model):,}"
          f"\n\tTotal size: {memory_requirement_gb(model):.03f} GB")
