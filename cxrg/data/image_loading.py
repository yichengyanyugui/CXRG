import os

from PIL import Image


def load_processed_image(image_root, image_path, processor):
    """
    Load one image and apply the original image processor.

    This preserves the original behavior:
        image = Image.open(os.path.join(image_root, image_path))
        image = processor(image, return_tensors='pt').pixel_values
    """
    with Image.open(os.path.join(image_root, image_path)) as image:
        return processor(image, return_tensors="pt").pixel_values
