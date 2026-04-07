import os
from functools import lru_cache
from typing import Any

import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

MODEL_NAME = os.getenv(
    "BLIP_MODEL",
    "Salesforce/blip-image-captioning-base"
)


@lru_cache(maxsize=1)
def load_model():
    processor = BlipProcessor.from_pretrained(MODEL_NAME)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.eval()
    return processor, model


def generate_caption(image: Any) -> str:
    try:
        processor, model = load_model()

        inputs = processor(images=image, return_tensors="pt")

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=40)

        caption = processor.decode(output[0], skip_special_tokens=True)
        return caption.strip()

    except Exception as e:
        print("BLIP ERROR:", str(e))
        return "Unable to generate caption"