import torch
import torch.nn as nn
from typing import Optional, List, Dict, Any
from peft import LoraConfig, inject_adapter_in_model
import lightning as pl
from ..data.simple_text_image import TextImageDataset
from modelscope.hub.api import HubApi
from ..models.utils import load_state_dict
from ..pipelines.qwen_image import QwenImagePipeline, ModelConfig
from ..models.qwen_image_dit import QwenImageDiT, RMSNorm


class FP8QwenImageTrainingModule(pl.LightningModule):
    """
    FP8 training module for Qwen Image models.
    This module selectively converts only the DiT model to FP8 while keeping
    VAE and text encoder in bf16 to avoid dtype compatibility issues.
    """

    def __init__(
        self,
        learning_rate=1e-4,
        use_gradient_checkpointing=True,
        state_dict_converter=None,
        model_configs: List[ModelConfig] = None,
        tokenizer_config: ModelConfig = None,
        lora_rank=4,
        lora_alpha=4,
        lora_target_modules="to_q,to_k,to_v,to_out,add_q_proj,add_k_proj,add_v_proj,to_add_out,img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1",
        init_lora_weights="kaiming",
        pretrained_lora_path=None,
        enable_fp8_dit=True,
        enable_fp8_attention=True,
    ):
        super().__init__()
        # Set parameters
        self.learning_rate = learning_rate
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.state_dict_converter = state_dict_converter
        self.lora_alpha = lora_alpha
        self.enable_fp8_dit = enable_fp8_dit
        self.enable_fp8_attention = enable_fp8_attention

        # Load models with selective FP8 conversion
        self.load_models_with_fp8(model_configs, tokenizer_config)

        # Add LoRA if specified
        if lora_target_modules:
            self.add_lora_to_model(
                self.pipe.dit,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_target_modules=lora_target_modules,
                init_lora_weights=init_lora_weights,
                pretrained_lora_path=pretrained_lora_path,
                state_dict_converter=state_dict_converter
            )

    def load_models_with_fp8(self, model_configs, tokenizer_config):
        """Load models with selective FP8 conversion for DiT only."""
        from ..models import ModelManager

        # Initialize model manager
        model_manager = ModelManager()

        # Load models with different dtypes
        for model_config in model_configs:
            model_config.download_if_necessary()

            # Determine dtype based on model type
            if "transformer" in model_config.origin_file_pattern:
                # DiT model - can use FP8 if enabled
                dtype = torch.float8_e4m3fn if self.enable_fp8_dit else torch.bfloat16
            else:
                # VAE and text encoder - keep in bf16 to avoid dtype issues
                dtype = torch.bfloat16

            model_manager.load_model(
                model_config.path,
                device=model_config.offload_device or "cpu",
                torch_dtype=model_config.offload_dtype or dtype
            )

        # Initialize pipeline with bf16 (for VAE compatibility)
        self.pipe = QwenImagePipeline(device="cpu", torch_dtype=torch.bfloat16)
        self.pipe.text_encoder = model_manager.fetch_model("qwen_image_text_encoder")
        self.pipe.dit = model_manager.fetch_model("qwen_image_dit")
        self.pipe.vae = model_manager.fetch_model("qwen_image_vae")

        # Load tokenizer if specified
        if tokenizer_config is not None and self.pipe.text_encoder is not None:
            tokenizer_config.download_if_necessary()
            from transformers import Qwen2Tokenizer
            self.pipe.tokenizer = Qwen2Tokenizer.from_pretrained(tokenizer_config.path)

        # Convert DiT to FP8 if enabled
        if self.enable_fp8_dit:
            self.convert_dit_to_fp8()

        # Set training scheduler
        self.pipe.scheduler.set_timesteps(1000, training=True)

        # Freeze VAE and text encoder
        self.freeze_parameters()

    def convert_dit_to_fp8(self):
        """Convert DiT model to FP8 using torchao.float8."""
        try:
            from torchao.float8 import convert_to_float8_training, Float8LinearConfig, ScalingType, CastConfig

            # Configure FP8 conversion for DiT
            config = Float8LinearConfig(
                enable_amax_init=False,
                enable_pre_and_post_forward=False,
                cast_config_input=CastConfig(scaling_type=ScalingType.DYNAMIC),
                cast_config_weight=CastConfig(scaling_type=ScalingType.DYNAMIC),
                cast_config_grad_output=CastConfig(scaling_type=ScalingType.DYNAMIC),
            )

            # Convert DiT to FP8
            convert_to_float8_training(self.pipe.dit, config=config)
            print("Successfully converted DiT model to FP8")

        except ImportError:
            print("Warning: torchao.float8 not available. Falling back to bf16.")
            self.enable_fp8_dit = False
        except Exception as e:
            print(f"Warning: Failed to convert DiT to FP8: {e}. Falling back to bf16.")
            self.enable_fp8_dit = False

    def freeze_parameters(self):
        """Freeze VAE and text encoder parameters."""
        if self.pipe.vae is not None:
            self.pipe.vae.requires_grad_(False)
            self.pipe.vae.eval()

        if self.pipe.text_encoder is not None:
            self.pipe.text_encoder.requires_grad_(False)
            self.pipe.text_encoder.eval()

        # Keep DiT trainable
        if self.pipe.dit is not None:
            self.pipe.dit.train()

    def add_lora_to_model(self, model, lora_rank=4, lora_alpha=4, lora_target_modules="to_q,to_k,to_v,to_out", init_lora_weights="gaussian", pretrained_lora_path=None, state_dict_converter=None):
        """Add LoRA to the DiT model."""
        self.lora_alpha = lora_alpha
        if init_lora_weights == "kaiming":
            init_lora_weights = True

        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            init_lora_weights=init_lora_weights,
            target_modules=lora_target_modules.split(","),
        )
        model = inject_adapter_in_model(lora_config, model)

        # Upcast LoRA parameters to fp32 for stability
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.to(torch.float32)

        # Load pretrained LoRA weights if specified
        if pretrained_lora_path is not None:
            state_dict = load_state_dict(pretrained_lora_path)
            if state_dict_converter is not None:
                state_dict = state_dict_converter(state_dict)
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            all_keys = [i for i, _ in model.named_parameters()]
            num_updated_keys = len(all_keys) - len(missing_keys)
            num_unexpected_keys = len(unexpected_keys)
            print(f"{num_updated_keys} parameters are loaded from {pretrained_lora_path}. {num_unexpected_keys} parameters are unexpected.")

    def training_step(self, batch, batch_idx):
        """Training step with FP8 support."""
        # Data
        text, image = batch["text"], batch["image"]

        # Prepare input parameters
        self.pipe.device = self.device
        prompt_emb = self.pipe.encode_prompt(text, positive=True)

        # VAE encoding - keep in bf16
        if "latents" in batch:
            latents = batch["latents"].to(dtype=torch.bfloat16, device=self.device)
        else:
            latents = self.pipe.vae_encoder(image.to(dtype=torch.bfloat16, device=self.device))

        noise = torch.randn_like(latents)
        timestep_id = torch.randint(0, self.pipe.scheduler.num_train_timesteps, (1,))
        timestep = self.pipe.scheduler.timesteps[timestep_id].to(self.device)
        extra_input = self.pipe.prepare_extra_input(latents)
        noisy_latents = self.pipe.scheduler.add_noise(latents, noise, timestep)
        training_target = self.pipe.scheduler.training_target(latents, noise, timestep)

        # Compute loss with FP8 attention if enabled
        noise_pred = self.pipe.denoising_model()(
            noisy_latents, timestep=timestep, **prompt_emb, **extra_input,
            use_gradient_checkpointing=self.use_gradient_checkpointing,
            enable_fp8_attention=self.enable_fp8_attention
        )

        # Ensure loss computation is in float32 for stability
        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * self.pipe.scheduler.training_weight(timestep)

        # Record log
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        """Configure optimizer for trainable parameters."""
        trainable_modules = filter(lambda p: p.requires_grad, self.pipe.denoising_model().parameters())
        optimizer = torch.optim.AdamW(trainable_modules, lr=self.learning_rate)
        return optimizer

    def on_save_checkpoint(self, checkpoint):
        """Save only trainable parameters."""
        checkpoint.clear()
        trainable_param_names = list(filter(lambda named_param: named_param[1].requires_grad, self.pipe.denoising_model().named_parameters()))
        trainable_param_names = set([named_param[0] for named_param in trainable_param_names])
        state_dict = self.pipe.denoising_model().state_dict()
        lora_state_dict = {}
        for name, param in state_dict.items():
            if name in trainable_param_names:
                lora_state_dict[name] = param
        if self.state_dict_converter is not None:
            lora_state_dict = self.state_dict_converter(lora_state_dict, alpha=self.lora_alpha)
        checkpoint.update(lora_state_dict)


def add_fp8_training_parsers(parser):
    """Add FP8 training specific arguments to parser."""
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
    return parser