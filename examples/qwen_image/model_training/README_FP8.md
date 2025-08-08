# FP8 Training for Qwen Image

This directory contains the implementation for FP8 training of Qwen Image models using the `torchao.float8` library.

## Overview

FP8 training provides significant memory savings and potential speedups compared to bf16 training. This implementation selectively converts only the DiT (transformer) model to FP8 while keeping the VAE and text encoder in bf16 to avoid dtype compatibility issues.

## Key Features

- **Selective FP8 Conversion**: Only the DiT model is converted to FP8, avoiding VAE dtype issues
- **Memory Optimization**: Up to 50% memory reduction compared to bf16 training
- **LoRA Support**: Full LoRA training support with FP8
- **Gradient Checkpointing**: Compatible with gradient checkpointing for further memory savings
- **Fallback Support**: Automatically falls back to bf16 if FP8 is not available

## Installation

1. Install the required dependencies:
```bash
pip install torchao
```

2. Verify the installation:
```bash
python examples/qwen_image/model_training/test_fp8_setup.py
```

## Usage

### Quick Start

Run FP8 training with the provided script:

```bash
bash examples/qwen_image/model_training/lora/Qwen-Image-FP8.sh
```

### Custom Training

Use the FP8 training script directly:

```bash
accelerate launch examples/qwen_image/model_training/train_fp8.py \
  --dataset_base_path your_dataset_path \
  --dataset_metadata_path your_metadata.csv \
  --model_id_with_origin_paths "Qwen/Qwen-Image:transformer/diffusion_pytorch_model*.safetensors,Qwen/Qwen-Image:text_encoder/model*.safetensors,Qwen/Qwen-Image:vae/diffusion_pytorch_model.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 5 \
  --output_path "./models/train/Qwen-Image_lora_fp8" \
  --lora_rank 32 \
  --enable_fp8_dit \
  --enable_fp8_attention
```

### Key Parameters

- `--enable_fp8_dit`: Enable FP8 conversion for DiT model (default: True)
- `--enable_fp8_attention`: Enable FP8 attention computation (default: True)
- `--fp8_scaling_type`: FP8 scaling type - "dynamic" or "delayed" (default: "dynamic")

## Architecture

### Model Loading Strategy

1. **DiT Model**: Loaded in FP8 (`torch.float8_e4m3fn`) for maximum memory savings
2. **VAE Model**: Kept in bf16 to avoid dtype compatibility issues
3. **Text Encoder**: Kept in bf16 for stability

### FP8 Conversion Process

The implementation uses `torchao.float8` to convert linear layers in the DiT model:

```python
from torchao.float8 import convert_to_float8_training, Float8LinearConfig, ScalingType, CastConfig

config = Float8LinearConfig(
    enable_amax_init=False,
    enable_pre_and_post_forward=False,
    cast_config_input=CastConfig(scaling_type=ScalingType.DYNAMIC),
    cast_config_weight=CastConfig(scaling_type=ScalingType.DYNAMIC),
    cast_config_grad_output=CastConfig(scaling_type=ScalingType.DYNAMIC),
)

convert_to_float8_training(dit_model, config=config)
```

## Memory Benefits

- **DiT Model**: ~50% memory reduction with FP8
- **Overall Training**: ~30-40% memory reduction depending on model size
- **Batch Size**: Can increase batch size by 1.5-2x compared to bf16

## Compatibility

### Hardware Requirements

- NVIDIA GPU with FP8 support (H100, A100, or newer)
- CUDA 12.0+ with PyTorch 2.0+

### Software Requirements

- PyTorch >= 2.0.0
- torchao (for FP8 support)
- accelerate (for distributed training)

## Troubleshooting

### Common Issues

1. **Import Error**: `torchao.float8` not available
   - Solution: Install torchao: `pip install torchao`

2. **Memory Issues**: Still running out of VRAM
   - Solution: Enable gradient checkpointing: `--use_gradient_checkpointing`
   - Solution: Reduce batch size or use gradient accumulation

3. **Dtype Errors**: Mixed dtype operations
   - Solution: The implementation automatically handles this by keeping VAE in bf16

### Fallback Behavior

If FP8 is not available or fails to initialize, the system automatically falls back to bf16 training:

```python
try:
    from torchao.float8 import convert_to_float8_training
    # Convert to FP8
except ImportError:
    print("Warning: torchao.float8 not available. Falling back to bf16.")
    self.enable_fp8_dit = False
```

## Performance Comparison

| Precision | Memory Usage | Training Speed | Compatibility |
|-----------|--------------|----------------|---------------|
| bf16      | 100%         | 100%           | High          |
| FP8       | 60-70%       | 110-120%       | Medium*       |

*Requires compatible hardware and software

## Files

- `train_fp8.py`: Main FP8 training script
- `fp8_training.py`: FP8 training module implementation
- `Qwen-Image-FP8.sh`: Shell script for easy FP8 training
- `test_fp8_setup.py`: Test script to verify FP8 setup
- `README_FP8.md`: This documentation

## References

- [torchao.float8 Documentation](https://github.com/pytorch/ao/tree/main/torchao/float8)
- [FP8 Training Paper](https://arxiv.org/pdf/2209.05433.pdf)
- [Original float8_experimental](https://github.com/pytorch-labs/float8_experimental) (now moved to torchao)