import torch, os, json
from diffsynth.pipelines.qwen_image import QwenImagePipeline, ModelConfig
from diffsynth.trainers.fp8_training import FP8QwenImageTrainingModule, add_fp8_training_parsers
from diffsynth.trainers.text_to_image import add_general_parsers, launch_training_task
from diffsynth.models.lora import QwenImageLoRAConverter
import argparse
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def qwen_image_fp8_parser():
    """Create parser for Qwen Image FP8 training."""
    parser = argparse.ArgumentParser(description="Train Qwen Image model with FP8")

    # Add general parsers
    parser = add_general_parsers(parser)
    parser = add_fp8_training_parsers(parser)

    # Model loading arguments
    parser.add_argument(
        "--model_paths",
        type=str,
        default=None,
        help="JSON string of model paths",
    )
    parser.add_argument(
        "--model_id_with_origin_paths",
        type=str,
        default="Qwen/Qwen-Image:transformer/diffusion_pytorch_model*.safetensors,Qwen/Qwen-Image:text_encoder/model*.safetensors,Qwen/Qwen-Image:vae/diffusion_pytorch_model.safetensors",
        help="Model ID and origin file patterns",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default=None,
        help="Tokenizer path",
    )

    # LoRA arguments
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="LoRA rank",
    )
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=32.0,
        help="LoRA alpha",
    )
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="to_q,to_k,to_v,to_out,add_q_proj,add_k_proj,add_v_proj,to_add_out,img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1",
        help="LoRA target modules",
    )
    parser.add_argument(
        "--init_lora_weights",
        type=str,
        default="kaiming",
        choices=["gaussian", "kaiming"],
        help="LoRA weight initialization",
    )
    parser.add_argument(
        "--pretrained_lora_path",
        type=str,
        default=None,
        help="Pretrained LoRA path",
    )
    parser.add_argument(
        "--align_to_opensource_format",
        default=False,
        action="store_true",
        help="Align to opensource format",
    )

    # Training arguments
    parser.add_argument(
        "--use_gradient_checkpointing",
        default=True,
        action="store_true",
        help="Use gradient checkpointing",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Gradient accumulation steps",
    )
    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
        help="Save steps",
    )
    parser.add_argument(
        "--find_unused_parameters",
        default=False,
        action="store_true",
        help="Find unused parameters",
    )
    parser.add_argument(
        "--dataset_num_workers",
        type=int,
        default=8,
        help="Dataset number of workers",
    )

    return parser


if __name__ == "__main__":
    parser = qwen_image_fp8_parser()
    args = parser.parse_args()

    # Prepare model configs
    model_configs = []
    if args.model_paths is not None:
        model_paths = json.loads(args.model_paths)
        model_configs += [ModelConfig(path=path) for path in model_paths]
    if args.model_id_with_origin_paths is not None:
        model_id_with_origin_paths = args.model_id_with_origin_paths.split(",")
        model_configs += [ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1]) for i in model_id_with_origin_paths]

    # Prepare tokenizer config
    tokenizer_config = None
    if args.tokenizer_path is not None:
        tokenizer_config = ModelConfig(path=args.tokenizer_path)
    else:
        tokenizer_config = ModelConfig(model_id="Qwen/Qwen-Image", origin_file_pattern="tokenizer/")

    # Create FP8 training model
    model = FP8QwenImageTrainingModule(
        learning_rate=args.learning_rate,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        state_dict_converter=QwenImageLoRAConverter.align_to_opensource_format if args.align_to_opensource_format else None,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_target_modules=args.lora_target_modules,
        init_lora_weights=args.init_lora_weights,
        pretrained_lora_path=args.pretrained_lora_path,
        enable_fp8_dit=args.enable_fp8_dit,
        enable_fp8_attention=args.enable_fp8_attention,
    )

    # Launch training
    launch_training_task(model, args)