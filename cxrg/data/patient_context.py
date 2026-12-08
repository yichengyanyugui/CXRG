def parse_patient_id_from_image_path(image_path: str) -> str:
    """
    Parse patient id from MLRG image path.

    Original behavior:
        image_path_split = image_path.split('/')
        cur_patient_id = '_'.join(image_path_split[1:3])
    """
    image_path_split = image_path.split("/")
    if "NLMCXR_png" in image_path_split:
        return image_path_split[-1].split("_", 1)[0]
    return "_".join(image_path_split[1:3])


def parse_patient_info_from_image_path(image_path: str) -> str:
    """
    Parse image-level patient info from MLRG image path.

    Original behavior:
        image_path_split = image_path.split('/')
        cur_patient_info = '_'.join(image_path_split[1:])
    """
    image_path_split = image_path.split("/")
    return "_".join(image_path_split[1:])


def parse_patient_context_from_image_path(image_path: str):
    """
    Return:
        patient_id, patient_info
    """
    patient_id = parse_patient_id_from_image_path(image_path)
    patient_info = parse_patient_info_from_image_path(image_path)

    return patient_id, patient_info
