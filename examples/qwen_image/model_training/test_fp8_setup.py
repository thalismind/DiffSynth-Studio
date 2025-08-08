#!/usr/bin/env python3
"""
Test script to verify FP8 training setup for Qwen Image.
This script tests the basic functionality without running full training.
"""

import torch
import sys
import os

# Add the project root to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))

from diffsynth.trainers.fp8_training import FP8QwenImageTrainingModule
from diffsynth.pipelines.qwen_image import ModelConfig
from diffsynth.models.lora import QwenImageLoRAConverter


def test_fp8_setup():
    """Test the FP8 training setup."""
    print("Testing FP8 training setup for Qwen Image...")

    # Test 1: Check if torchao.float8 is available
    try:
        from torchao.float8 import convert_to_float8_training
        print("✓ torchao.float8 is available")
    except ImportError as e:
        print(f"✗ torchao.float8 not available: {e}")
        print("Please install torchao: pip install torchao")
        return False

    # Test 2: Check if FP8 dtype is available
    try:
        fp8_dtype = torch.float8_e4m3fn
        print("✓ FP8 dtype (float8_e4m3fn) is available")
    except AttributeError:
        print("✗ FP8 dtype not available")
        return False

    # Test 3: Test model loading with FP8
    try:
        # Create minimal model configs for testing
        model_configs = [
            ModelConfig(
                model_id="Qwen/Qwen-Image",
                origin_file_pattern="transformer/diffusion_pytorch_model*.safetensors"
            ),
            ModelConfig(
                model_id="Qwen/Qwen-Image",
                origin_file_pattern="text_encoder/model*.safetensors"
            ),
            ModelConfig(
                model_id="Qwen/Qwen-Image",
                origin_file_pattern="vae/diffusion_pytorch_model.safetensors"
            ),
        ]

        tokenizer_config = ModelConfig(
            model_id="Qwen/Qwen-Image",
            origin_file_pattern="tokenizer/"
        )

        # Create FP8 training module
        model = FP8QwenImageTrainingModule(
            learning_rate=1e-4,
            use_gradient_checkpointing=True,
            state_dict_converter=QwenImageLoRAConverter.align_to_opensource_format,
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            lora_rank=4,
            lora_alpha=4,
            lora_target_modules="to_q,to_k,to_v,to_out",
            enable_fp8_dit=True,
            enable_fp8_attention=True,
        )

        print("✓ FP8 training module created successfully")

        # Test 4: Check if DiT was converted to FP8
        if hasattr(model, 'pipe') and model.pipe.dit is not None:
            print("✓ DiT model loaded successfully")

            # Check if any linear layers are in FP8
            fp8_layers = 0
            total_layers = 0
            for module in model.pipe.dit.modules():
                if isinstance(module, torch.nn.Linear):
                    total_layers += 1
                    if hasattr(module, 'weight') and module.weight.dtype == torch.float8_e4m3fn:
                        fp8_layers += 1

            if fp8_layers > 0:
                print(f"✓ {fp8_layers}/{total_layers} linear layers converted to FP8")
            else:
                print(f"⚠ {total_layers} linear layers found, but none converted to FP8")

        return True

    except Exception as e:
        print(f"✗ Error creating FP8 training module: {e}")
        return False


def test_memory_usage():
    """Test memory usage with FP8 vs bf16."""
    print("\nTesting memory usage...")

    try:
        # Create a simple tensor to test memory usage
        shape = (1024, 1024)

        # Test bf16
        torch.cuda.empty_cache()
        bf16_tensor = torch.randn(shape, dtype=torch.bfloat16, device='cuda')
        bf16_memory = torch.cuda.memory_allocated()

        # Test FP8
        torch.cuda.empty_cache()
        fp8_tensor = torch.randn(shape, dtype=torch.float8_e4m3fn, device='cuda')
        fp8_memory = torch.cuda.memory_allocated()

        memory_reduction = (bf16_memory - fp8_memory) / bf16_memory * 100
        print(f"✓ BF16 memory: {bf16_memory / 1024**2:.2f} MB")
        print(f"✓ FP8 memory: {fp8_memory / 1024**2:.2f} MB")
        print(f"✓ Memory reduction: {memory_reduction:.1f}%")

        return True

    except Exception as e:
        print(f"✗ Error testing memory usage: {e}")
        return False


if __name__ == "__main__":
    print("FP8 Training Setup Test for Qwen Image")
    print("=" * 50)

    # Run tests
    setup_ok = test_fp8_setup()
    memory_ok = test_memory_usage()

    print("\n" + "=" * 50)
    if setup_ok and memory_ok:
        print("✓ All tests passed! FP8 training setup is ready.")
        print("\nTo start FP8 training, run:")
        print("bash examples/qwen_image/model_training/lora/Qwen-Image-FP8.sh")
    else:
        print("✗ Some tests failed. Please check the setup.")
        sys.exit(1)