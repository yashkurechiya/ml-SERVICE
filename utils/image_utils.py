from io import BytesIO
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def read_image_from_upload(contents: bytes) -> Tuple[np.ndarray, Image.Image]:
    pil_img = Image.open(BytesIO(contents)).convert("RGB")
    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return cv_img, pil_img
