from typing import Any, List, Sequence, Tuple

from cxrg.data.image_loading import load_processed_image
from cxrg.data.patient_context import (
    parse_patient_context_from_image_path,
    parse_patient_id_from_image_path,
    parse_patient_info_from_image_path,
)


def collect_current_and_multiview_images(
    anchor_scans: Sequence[Any],
    auxiliary_scans: Sequence[Any],
    image_root: str,
    processor,
    is_multiview_learning: bool,
) -> Tuple[List[Any], List[str], List[str], List[str]]:
    """
    Collect anchor-scan images and optional multiview images.

    Preserves the original MLRG collate behavior:
        1. load anchor image
        2. parse patient_id / patient_info from image_path
        3. optionally load auxiliary multiview images
        4. skip duplicate current patient_info
    """
    images = []
    view_positions = []
    patient_ids = []
    patient_info = []

    # 1. preprocess batch anchor images
    for anchor_item in anchor_scans:
        image_path, view_position = (
            anchor_item["image_path"][0],
            anchor_item["view_position"][0],
        )

        current_patient_id, current_patient_info = parse_patient_context_from_image_path(
            image_path
        )

        patient_info.append(current_patient_info)
        patient_ids.append(current_patient_id)

        image = load_processed_image(image_root, image_path, processor)
        images.append(image)
        view_positions.append(view_position)

    # 2. preprocess multiview images
    if is_multiview_learning:
        for auxiliary_item in auxiliary_scans:
            multiview_images = auxiliary_item["image_path"]
            multiview_view_positions = auxiliary_item["view_position"]

            for multiview_image_path, multiview_view_position in zip(
                multiview_images,
                multiview_view_positions,
            ):
                current_patient_info = parse_patient_info_from_image_path(
                    multiview_image_path
                )

                if current_patient_info in patient_info:
                    continue

                current_patient_id = parse_patient_id_from_image_path(
                    multiview_image_path
                )

                patient_info.append(current_patient_info)
                patient_ids.append(current_patient_id)

                image = load_processed_image(image_root, multiview_image_path, processor)
                images.append(image)
                view_positions.append(multiview_view_position)

    return images, view_positions, patient_ids, patient_info
