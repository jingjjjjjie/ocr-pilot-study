#!/usr/bin/env python3
"""
Fine-tuning script for Qwen3-VL with configurable LoRA and quantization.

Usage:
    python src/finetune.py --config configs/lora_8bit.yaml
    python src/finetune.py --config configs/full_ft.yaml

Note: The GPU selection from config will be applied, but for best results,
you can also set CUDA_VISIBLE_DEVICES before running:
    CUDA_VISIBLE_DEVICES=0 python src/finetune.py --config configs/lora_8bit.yaml
"""

import argparse
import json
import os
import yaml
import matplotlib.pyplot as plt
import torch
from datasets import Dataset
from PIL import Image
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    Qwen3VLForConditionalGeneration,
)
from swanlab.integration.transformers import SwanLabCallback
from src.utils.processing import Qwen3VLDataCollator, process_func


def print_vram():
    """Print VRAM usage for all available GPUs."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            free, total = torch.cuda.mem_get_info(i)
            used = total - free
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  Total: {total/1024**3:.2f} GB | Used: {used/1024**3:.2f} GB | Free: {free/1024**3:.2f} GB")
    else:
        print("No CUDA GPUs available")


def load_config(config_path):
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_model(config):
    """Load model with optional quantization."""
    model_cfg = config['model']
    model_id = model_cfg['id']
    dtype = model_cfg['dtype']
    quantize = model_cfg.get('quantize')
    device_map = model_cfg.get('device_map', 'auto')

    quant_config = None
    if quantize == '4bit':
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, dtype),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    elif quantize == '8bit':
        quant_config = BitsAndBytesConfig(load_in_8bit=True)

    load_kwargs = {
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if quant_config:
        load_kwargs["quantization_config"] = quant_config
    else:
        load_kwargs["dtype"] = getattr(torch, dtype)

    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    model.config.use_cache = False
    return model


def apply_lora(model, config):
    """Apply LoRA adapters to model."""
    lora_cfg = config['lora']
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=lora_cfg['target_modules'],
        modules_to_save=lora_cfg.get('modules_to_save'),
        layers_to_transform=lora_cfg.get('layers_to_transform'),
        layers_pattern=lora_cfg.get('layers_pattern'),
        inference_mode=False,
        r=lora_cfg['r'],
        lora_alpha=lora_cfg['alpha'],
        lora_dropout=lora_cfg['dropout'],
        bias=lora_cfg.get('bias', 'none'),
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.enable_input_require_grads()
    return peft_model


def load_data(json_path, image_dir):
    """Load annotation JSON and convert to dataset examples."""
    with open(json_path, "r") as f:
        data = json.load(f)

    examples = []
    for entry in data["data"]:
        image_path = os.path.join(image_dir, entry["image_path"])
        image = Image.open(image_path).convert("RGB")

        annotations = entry["annotations"]
        text = json.dumps(annotations, ensure_ascii=False) if isinstance(annotations, (dict, list)) else str(annotations)

        examples.append({"image": image, "text": text})
    return examples


def save_loss_plot(trainer, output_dir):
    """Save training and validation loss curves."""
    logs = trainer.state.log_history

    # Training loss
    train_steps = [log["step"] for log in logs if "loss" in log]
    train_losses = [log["loss"] for log in logs if "loss" in log]

    # Validation loss
    eval_steps = [log["step"] for log in logs if "eval_loss" in log]
    eval_losses = [log["eval_loss"] for log in logs if "eval_loss" in log]

    if not train_steps and not eval_steps:
        return

    plt.figure()
    if train_steps:
        plt.plot(train_steps, train_losses, label="Train Loss")
    if eval_steps:
        plt.plot(eval_steps, eval_losses, label="Val Loss")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, "loss_plot.png"))
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    args = parser.parse_args()

    print("=" * 80)
    print(f"Loading config: {args.config}")
    config = load_config(args.config)
    print("✓ Config loaded")

    # Set CUDA_VISIBLE_DEVICES from config
    gpu = config.get('gpu', '0')
    if 'CUDA_VISIBLE_DEVICES' not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        print(f"Setting CUDA_VISIBLE_DEVICES={gpu}")
    else:
        print(f"CUDA_VISIBLE_DEVICES already set to: {os.environ['CUDA_VISIBLE_DEVICES']}")

    torch.cuda.empty_cache()

    output_dir = config['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("CONFIGURATION")
    print("=" * 80)
    print(f"Model: {config['model']['id']}")
    print(f"Quantization: {config['model'].get('quantize', 'None')}")
    print(f"LoRA: {'Enabled' if config.get('lora', {}).get('enabled', False) else 'Disabled'}")
    if config.get('lora', {}).get('enabled', False):
        print(f"  - Rank: {config['lora']['r']}")
        print(f"  - Alpha: {config['lora']['alpha']}")
    print(f"Output directory: {output_dir}")
    print(f"GPU config: {config.get('gpu', '0')}")

    print("\n" + "=" * 80)
    print("INITIAL GPU MEMORY")
    print("=" * 80)
    print_vram()

    # Load model
    print("\n" + "=" * 80)
    print("LOADING MODEL")
    print("=" * 80)
    model = load_model(config)
    print("✓ Model loaded")
    print(f"  Memory footprint: {model.get_memory_footprint():,} bytes ({model.get_memory_footprint() / 1024**3:.2f} GB)")

    print("\nGPU memory after model load:")
    print_vram()

    if config.get('lora', {}).get('enabled', False):
        print("\n" + "-" * 80)
        print("Applying LoRA adapters...")
        model = apply_lora(model, config)
        print("✓ LoRA applied")
        model.print_trainable_parameters()
        print("\nGPU memory after LoRA:")
        print_vram()

    model_id = config['model']['id']
    print("\n" + "-" * 80)
    print("Loading tokenizer and processor...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=False)
    processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
    print("✓ Tokenizer and processor loaded")

    # Load data
    print("\n" + "=" * 80)
    print("LOADING DATA")
    print("=" * 80)
    data_cfg = config['data']
    print(f"Train JSON: {data_cfg['train_json']}")
    print(f"Test JSON: {data_cfg['test_json']}")

    train_samples = load_data(data_cfg['train_json'], data_cfg['train_image_dir'])
    print(f"✓ Loaded {len(train_samples)} training samples")

    test_samples = load_data(data_cfg['test_json'], data_cfg['test_image_dir'])
    print(f"✓ Loaded {len(test_samples)} test samples")

    train_dataset = Dataset.from_list(train_samples)
    test_dataset = Dataset.from_list(test_samples)

    # Load prompt from file if it's a path, otherwise use as-is
    prompt = data_cfg['prompt']
    if prompt.endswith('.txt'):
        print(f"\nLoading prompt from file: {prompt}")
        with open(prompt, 'r') as f:
            prompt = f.read().strip()
        print(f"✓ Prompt loaded ({len(prompt)} characters)")
    else:
        print(f"\nUsing inline prompt ({len(prompt)} characters)")

    print("\n" + "-" * 80)
    print(f"Mapping train dataset ({len(train_samples)} samples)...")
    map_kwargs = {
        "tokenizer": tokenizer,
        "processor": processor,
        "prompt": prompt
    }
    train_dataset = train_dataset.map(
        process_func,
        remove_columns=train_dataset.column_names,
        fn_kwargs=map_kwargs,
        load_from_cache_file=False,
    )
    print("✓ Train dataset mapped")

    print(f"\nMapping test dataset ({len(test_samples)} samples)...")
    test_dataset = test_dataset.map(
        process_func,
        remove_columns=test_dataset.column_names,
        fn_kwargs=map_kwargs,
        load_from_cache_file=False,
    )
    print("✓ Test dataset mapped")

    # Training arguments - only include what's in config
    print("\n" + "=" * 80)
    print("TRAINING SETUP")
    print("=" * 80)
    train_cfg = config['training']
    training_kwargs = {k: v for k, v in train_cfg.items() if v is not None}
    training_kwargs['output_dir'] = output_dir

    training_args = TrainingArguments(**training_kwargs)
    print("✓ Training arguments configured")
    print(f"  Epochs: {train_cfg.get('num_train_epochs', 1)}")
    print(f"  Batch size: {train_cfg.get('per_device_train_batch_size', 1)}")
    print(f"  Gradient accumulation: {train_cfg.get('gradient_accumulation_steps', 1)}")
    print(f"  Learning rate: {train_cfg.get('learning_rate', 1e-5)}")
    print(f"  Gradient checkpointing: {train_cfg.get('gradient_checkpointing', False)}")

    # Callbacks
    callbacks = []
    if config.get('swanlab', {}).get('enabled', True):
        swanlab_cfg = config['swanlab']
        callbacks.append(SwanLabCallback(
            project=swanlab_cfg['project'],
            experiment_name=swanlab_cfg['experiment_name'],
            config=config,
        ))
        print(f"\n✓ SwanLab callback configured")
        print(f"  Project: {swanlab_cfg['project']}")
        print(f"  Experiment: {swanlab_cfg['experiment_name']}")

    print("\n" + "-" * 80)
    print("Initializing trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=Qwen3VLDataCollator(tokenizer=tokenizer),
        callbacks=callbacks,
    )
    print("✓ Trainer initialized")

    print("\nGPU memory before training:")
    print_vram()

    # Train and evaluate
    print("\n" + "=" * 80)
    print("TRAINING")
    print("=" * 80)
    trainer.train()

    print("\nGPU memory after training:")
    print_vram()

    print("\n" + "=" * 80)
    print("EVALUATION")
    print("=" * 80)
    torch.cuda.empty_cache()
    eval_results = trainer.evaluate()
    print("✓ Evaluation complete")
    print(f"Results: {eval_results}")

    # Save
    print("\n" + "=" * 80)
    print("SAVING")
    print("=" * 80)
    print("Saving loss plot...")
    save_loss_plot(trainer, output_dir)
    print("✓ Loss plot saved")

    print("\nSaving model...")
    trainer.model.save_pretrained(output_dir)
    print("✓ Model saved")

    print("\nSaving tokenizer...")
    tokenizer.save_pretrained(output_dir)
    print("✓ Tokenizer saved")

    print("\nSaving processor...")
    processor.save_pretrained(output_dir)
    print("✓ Processor saved")

    print("\n" + "=" * 80)
    print(f"✓ ALL DONE! Results saved to: {output_dir}")
    print("=" * 80)
    print("\nFinal GPU memory:")
    print_vram()


if __name__ == "__main__":
    main()
