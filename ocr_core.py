from __future__ import annotations

"""
Reusable OCR core for the CLI and desktop UI.
"""

import itertools
import logging
import os
from pathlib import Path
import sys
import threading
import time
import warnings
from contextlib import contextmanager

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

INITIAL_DIR = r"C:\Users\ech70844\Downloads\Quick Share"
MODEL_NAME = "datalab-to/chandra-ocr-2"
USE_4BIT = True
MAX_OUTPUT_TOKENS = 2048
MAX_IMAGE_SIZE = (2048, 1536)
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _get_torch_module():
    import torch

    return torch


def _get_image_module():
    from PIL import Image

    return Image


def _get_transformers_symbols():
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    return AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


def _emit_status(status_callback, message: str) -> None:
    if status_callback is not None:
        status_callback(message)


@contextmanager
def spinner(message: str, enabled: bool = True):
    """Ollama-style braille spinner shown while a blocking call runs."""
    stream = sys.stderr
    enabled = enabled and callable(getattr(stream, "isatty", None)) and stream.isatty()
    if not enabled:
        yield
        return

    frames = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    stop = threading.Event()

    def spin():
        for frame in itertools.cycle(frames):
            if stop.is_set():
                break
            stream.write(f"\r{frame} {message}")
            stream.flush()
            time.sleep(0.08)

    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        stream.write("\r" + " " * (len(message) + 2) + "\r")
        stream.flush()


def configure_runtime_noise() -> None:
    """Silence known non-actionable dependency warnings for local OCR runs."""
    warnings.filterwarnings(
        "ignore",
        message=r".*_check_is_size will be removed in a future PyTorch release.*",
        category=FutureWarning,
    )
    logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)
    logging.getLogger("transformers.models.qwen3_5.modeling_qwen3_5").setLevel(logging.ERROR)
    logging.getLogger("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe").setLevel(logging.ERROR)
    logging.getLogger("transformers.models.qwen3_next.modeling_qwen3_next").setLevel(logging.ERROR)


def configure_padding(model, processor) -> None:
    """Set an explicit pad token so generation does not warn on open-ended decoding."""
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    if pad_token_id is not None:
        model.config.pad_token_id = pad_token_id
        model.generation_config.pad_token_id = pad_token_id


def load_model(*, status_callback=None, console: bool = True, use_spinner: bool = True):
    """Download (if needed) and load Chandra OCR 2."""
    torch = _get_torch_module()
    AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig = _get_transformers_symbols()

    if console:
        print(f"Loading {MODEL_NAME}...")
        print("(first run will download ~8-10GB — subsequent runs use the cache)\n")

        if USE_4BIT:
            print("Using 4-bit quantization to fit on 8GB GPU.")

    _emit_status(status_callback, "Loading OCR model...")

    if USE_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        bnb_config = None

    with spinner("Loading model...", enabled=use_spinner):
        if bnb_config is not None:
            model = AutoModelForImageTextToText.from_pretrained(
                MODEL_NAME,
                quantization_config=bnb_config,
                device_map="auto",
            )
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                MODEL_NAME,
                dtype=torch.bfloat16,
                device_map="auto",
            )
        model.eval()
        processor = AutoProcessor.from_pretrained(MODEL_NAME)
        processor.tokenizer.padding_side = "left"
        configure_padding(model, processor)

    loaded_message = (
        f"Model loaded on {next(model.parameters()).device} "
        f"(4-bit active: {bool(getattr(model, 'is_loaded_in_4bit', False))})"
    )
    if console:
        print(loaded_message)
    _emit_status(status_callback, loaded_message)
    return model, processor


def generate_layout_markdown(
    image: Image.Image,
    model,
    processor,
    *,
    status_callback=None,
    use_spinner: bool = True,
) -> str:
    """Run Chandra OCR with the current Transformers chat-template API."""
    torch = _get_torch_module()

    from chandra.model.util import scale_to_fit
    from chandra.output import parse_markdown
    from chandra.prompts import PROMPT_MAPPING

    prompt = PROMPT_MAPPING["ocr_layout"]
    scaled_image = scale_to_fit(image, max_size=MAX_IMAGE_SIZE)
    conversation = [[
        {
            "role": "user",
            "content": [
                {"type": "image", "image": scaled_image},
                {"type": "text", "text": prompt},
            ],
        }
    ]]

    inputs = processor.apply_chat_template(
        conversation,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs={"padding": True},
    )
    inputs = inputs.to(model.device)

    eos_token_id = model.generation_config.eos_token_id
    if eos_token_id is None:
        eos_token_ids = []
    elif isinstance(eos_token_id, int):
        eos_token_ids = [eos_token_id]
    else:
        eos_token_ids = list(eos_token_id)

    im_end_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end_id is not None and im_end_id not in eos_token_ids:
        eos_token_ids.append(im_end_id)

    _emit_status(status_callback, "Generating markdown...")
    with torch.inference_mode(), spinner("Transcribing...", enabled=use_spinner):
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_OUTPUT_TOKENS,
            eos_token_id=eos_token_ids or None,
            pad_token_id=model.generation_config.pad_token_id,
            use_cache=True,
        )

    generated_ids_trimmed = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return parse_markdown(output_text[0])


def transcribe(
    image_path: str | Path,
    model,
    processor,
    *,
    status_callback=None,
    console: bool = True,
    use_spinner: bool = True,
) -> str:
    """Run OCR on a single image and return Markdown."""
    Image = _get_image_module()

    path = Path(image_path)
    image = Image.open(path).convert("RGB")
    processing_message = f"Processing image: {path}"
    size_message = f"Image size: {image.size}"
    speed_message = (
        f"Speed preset: max image {MAX_IMAGE_SIZE[0]}x{MAX_IMAGE_SIZE[1]}, "
        f"max output tokens {MAX_OUTPUT_TOKENS}"
    )

    if console:
        print(processing_message)
        print(f"{size_message}\n")
        print(f"{speed_message}\n")

    _emit_status(status_callback, f"Preparing {path.name}...")
    _emit_status(status_callback, size_message)
    return generate_layout_markdown(
        image,
        model,
        processor,
        status_callback=status_callback,
        use_spinner=use_spinner,
    )