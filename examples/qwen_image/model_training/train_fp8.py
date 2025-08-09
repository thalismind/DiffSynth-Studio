import torch, os, json
from diffsynth.pipelines.qwen_image import QwenImagePipeline, ModelConfig
from diffsynth.trainers.fp8_training import FP8QwenImageTrainingModule
from diffsynth.trainers.text_to_image import add_general_parsers
from diffsynth.trainers.utils import ImageDataset, ModelLogger, launch_training_task
from diffsynth.models.lora import QwenImageLoRAConverter
import argparse
import lightning as pl
import os
import torch
import torchvision
from torchvision import transforms
import pandas as pd
from PIL import Image
import lightning as pl
from diffsynth.trainers.fp8_training import FP8QwenImageTrainingModule
from diffsynth.trainers.text_to_image import add_general_parsers
from diffsynth.pipelines.qwen_image import ModelConfig


class CustomImageDataset(torch.utils.data.Dataset):
    """Custom dataset that works with the current structure but returns tensors like TextImageDataset."""

    def __init__(self, dataset_base_path, dataset_metadata_path, height=1024, width=1024, center_crop=True, random_flip=False, steps_per_epoch=10000):
        self.steps_per_epoch = steps_per_epoch

        # Load metadata
        metadata = pd.read_csv(dataset_metadata_path)
        self.path = [os.path.join(dataset_base_path, file_name) for file_name in metadata["image"]]
        self.text = metadata["prompt"].to_list()

        self.height = height
        self.width = width
        self.image_processor = transforms.Compose(
            [
                transforms.CenterCrop((height, width)) if center_crop else transforms.RandomCrop((height, width)),
                transforms.RandomHorizontalFlip() if random_flip else transforms.Lambda(lambda x: x),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __getitem__(self, index):
        data_id = torch.randint(0, len(self.path), (1,))[0]
        data_id = (data_id + index) % len(self.path)  # For fixed seed.
        text = self.text[data_id]
        image = Image.open(self.path[data_id]).convert("RGB")
        target_height, target_width = self.height, self.width
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        shape = [round(height*scale), round(width*scale)]
        image = torchvision.transforms.functional.resize(image, shape, interpolation=transforms.InterpolationMode.BILINEAR)
        image = self.image_processor(image)
        return {"text": text, "image": image}

    def __len__(self):
        return self.steps_per_epoch


def launch_fp8_training_task(model, args):
    """Custom launch function for FP8 training that uses CustomImageDataset."""
    # Handle dataset path mapping
    if hasattr(args, 'dataset_path') and args.dataset_path and not hasattr(args, 'dataset_base_path'):
        args.dataset_base_path = args.dataset_path

    # Debug: Print dataset arguments
    print("DEBUG: Dataset arguments:")
    print(f"  dataset_base_path: {getattr(args, 'dataset_base_path', 'NOT SET')}")
    print(f"  dataset_metadata_path: {getattr(args, 'dataset_metadata_path', 'NOT SET')}")
    print(f"  height: {getattr(args, 'height', 'NOT SET')}")
    print(f"  width: {getattr(args, 'width', 'NOT SET')}")

    # dataset and data loader - use CustomImageDataset that works with current structure
    dataset = CustomImageDataset(
        dataset_base_path=args.dataset_base_path,
        dataset_metadata_path=args.dataset_metadata_path,
        height=args.height,
        width=args.width,
        center_crop=args.center_crop,
        random_flip=args.random_flip,
        steps_per_epoch=args.steps_per_epoch * args.batch_size
    )
    train_loader = torch.utils.data.DataLoader(
        dataset,
        shuffle=True,
        batch_size=args.batch_size,
        num_workers=args.dataloader_num_workers
    )

    # train
    if args.use_swanlab:
        from swanlab.integration.pytorch_lightning import SwanLabLogger
        swanlab_config = {"UPPERFRAMEWORK": "DiffSynth-Studio"}
        swanlab_config.update(vars(args))
        swanlab_logger = SwanLabLogger(
            project="diffsynth_studio",
            name="diffsynth_studio",
            config=swanlab_config,
            mode=args.swanlab_mode,
            logdir=os.path.join(args.output_path, "swanlog"),
        )
        logger = [swanlab_logger]
    else:
        logger = None

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices="auto",
        precision=args.precision,
        strategy=args.training_strategy,
        default_root_dir=args.output_path,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=[pl.pytorch.callbacks.ModelCheckpoint(save_top_k=-1)],
        logger=logger,
    )
    trainer.fit(model=model, train_dataloaders=train_loader)

    # Upload models
    if args.modelscope_model_id is not None and args.modelscope_access_token is not None:
        print(f"Uploading models to modelscope. model_id: {args.modelscope_model_id} local_path: {trainer.log_dir}")
        with open(os.path.join(trainer.log_dir, "configuration.json"), "w", encoding="utf-8") as f:
            f.write('{"framework":"Pytorch","task":"text-to-image-synthesis"}\n')
        from modelscope.hub.api import HubApi
        api = HubApi()
        api.login(args.modelscope_access_token)
        api.push_model(model_id=args.modelscope_model_id, model_dir=trainer.log_dir)


def qwen_image_fp8_parser():
    """Create parser for Qwen Image FP8 training."""
    # Use conflict_handler='resolve' to handle any argument conflicts
    parser = argparse.ArgumentParser(
        description="Train Qwen Image model with FP8",
        conflict_handler='resolve'
    )

    # Add general parsers first
    parser = add_general_parsers(parser)

    # Make dataset_path optional since we use dataset_base_path
    for action in parser._actions:
        if action.dest == 'dataset_path':
            action.required = False
            action.help = "Dataset path (optional, use --dataset_base_path instead)"

    # Add FP8-specific arguments
    parser.add_argument(
        "--enable_fp8_dit",
        default=True,
        action="store_true",
        help="Enable FP8 training for DiT model",
    )
    parser.add_argument(
        "--enable_fp8_attention",
        default=True,
        action="store_true",
        help="Enable FP8 attention computation",
    )
    parser.add_argument(
        "--fp8_scaling_type",
        type=str,
        default="dynamic",
        choices=["dynamic", "delayed"],
        help="FP8 scaling type for training",
    )

    # Add model loading arguments (only if not already present)
    if not any(arg.dest == 'model_paths' for arg in parser._actions):
        parser.add_argument(
            "--model_paths",
            type=str,
            default=None,
            help="JSON string of model paths",
        )

    if not any(arg.dest == 'model_id_with_origin_paths' for arg in parser._actions):
        parser.add_argument(
            "--model_id_with_origin_paths",
            type=str,
            default="Qwen/Qwen-Image:transformer/diffusion_pytorch_model*.safetensors,Qwen/Qwen-Image:text_encoder/model*.safetensors,Qwen/Qwen-Image:vae/diffusion_pytorch_model.safetensors",
            help="Model ID and origin file patterns",
        )

    if not any(arg.dest == 'tokenizer_path' for arg in parser._actions):
        parser.add_argument(
            "--tokenizer_path",
            type=str,
            default=None,
            help="Tokenizer path",
        )

    # Add LoRA arguments (only if not already present)
    if not any(arg.dest == 'lora_rank' for arg in parser._actions):
        parser.add_argument(
            "--lora_rank",
            type=int,
            default=32,
            help="LoRA rank",
        )

    if not any(arg.dest == 'lora_alpha' for arg in parser._actions):
        parser.add_argument(
            "--lora_alpha",
            type=float,
            default=32.0,
            help="LoRA alpha",
        )

    if not any(arg.dest == 'lora_target_modules' for arg in parser._actions):
        parser.add_argument(
            "--lora_target_modules",
            type=str,
            default="to_q,to_k,to_v,to_out,add_q_proj,add_k_proj,add_v_proj,to_add_out,img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1",
            help="LoRA target modules",
        )

    if not any(arg.dest == 'init_lora_weights' for arg in parser._actions):
        parser.add_argument(
            "--init_lora_weights",
            type=str,
            default="kaiming",
            choices=["gaussian", "kaiming"],
            help="LoRA weight initialization",
        )

    if not any(arg.dest == 'pretrained_lora_path' for arg in parser._actions):
        parser.add_argument(
            "--pretrained_lora_path",
            type=str,
            default=None,
            help="Pretrained LoRA path",
        )

    if not any(arg.dest == 'align_to_opensource_format' for arg in parser._actions):
        parser.add_argument(
            "--align_to_opensource_format",
            default=False,
            action="store_true",
            help="Align to opensource format",
        )

    # Add training arguments (only if not already present)
    if not any(arg.dest == 'use_gradient_checkpointing' for arg in parser._actions):
        parser.add_argument(
            "--use_gradient_checkpointing",
            default=True,
            action="store_true",
            help="Use gradient checkpointing",
        )

    if not any(arg.dest == 'gradient_accumulation_steps' for arg in parser._actions):
        parser.add_argument(
            "--gradient_accumulation_steps",
            type=int,
            default=1,
            help="Gradient accumulation steps",
        )

    if not any(arg.dest == 'save_steps' for arg in parser._actions):
        parser.add_argument(
            "--save_steps",
            type=int,
            default=500,
            help="Save steps",
        )

    if not any(arg.dest == 'find_unused_parameters' for arg in parser._actions):
        parser.add_argument(
            "--find_unused_parameters",
            default=False,
            action="store_true",
            help="Find unused parameters",
        )

    if not any(arg.dest == 'dataset_num_workers' for arg in parser._actions):
        parser.add_argument(
            "--dataset_num_workers",
            type=int,
            default=8,
            help="Dataset number of workers",
        )

    # Add additional arguments that might be needed
    if not any(arg.dest == 'dataset_path' for arg in parser._actions):
        parser.add_argument(
            "--dataset_path",
            type=str,
            default=None,
            help="Dataset path (should contain train/metadata.csv)",
        )

    if not any(arg.dest == 'dataset_base_path' for arg in parser._actions):
        parser.add_argument(
            "--dataset_base_path",
            type=str,
            default=None,
            help="Dataset base path (alternative to dataset_path)",
        )

    if not any(arg.dest == 'dataset_metadata_path' for arg in parser._actions):
        parser.add_argument(
            "--dataset_metadata_path",
            type=str,
            default=None,
            help="Dataset metadata path",
        )

    if not any(arg.dest == 'max_pixels' for arg in parser._actions):
        parser.add_argument(
            "--max_pixels",
            type=int,
            default=1048576,
            help="Maximum pixels per image",
        )

    if not any(arg.dest == 'dataset_repeat' for arg in parser._actions):
        parser.add_argument(
            "--dataset_repeat",
            type=int,
            default=50,
            help="Dataset repeat count",
        )

    if not any(arg.dest == 'data_file_keys' for arg in parser._actions):
        parser.add_argument(
            "--data_file_keys",
            type=str,
            default="image",
            help="Data file keys (comma-separated)",
        )

    if not any(arg.dest == 'num_epochs' for arg in parser._actions):
        parser.add_argument(
            "--num_epochs",
            type=int,
            default=5,
            help="Number of epochs",
        )

    if not any(arg.dest == 'remove_prefix_in_ckpt' for arg in parser._actions):
        parser.add_argument(
            "--remove_prefix_in_ckpt",
            type=str,
            default="pipe.dit.",
            help="Remove prefix in checkpoint",
        )

    if not any(arg.dest == 'lora_base_model' for arg in parser._actions):
        parser.add_argument(
            "--lora_base_model",
            type=str,
            default="dit",
            help="LoRA base model",
        )

    if not any(arg.dest == 'use_gradient_checkpointing_offload' for arg in parser._actions):
        parser.add_argument(
            "--use_gradient_checkpointing_offload",
            default=False,
            action="store_true",
            help="Use gradient checkpointing with offload",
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

    # Launch training with custom function
    launch_fp8_training_task(model, args)