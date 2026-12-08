def iter_unique_latest_prior_scans(prior_studies, patient_ids):
    """
    Iterate unique latest prior scans.

    This preserves the original behavior:
        valid_prior_images = []
        for p_study, p_patient_id in zip(prior_studies, patient_ids[:len(prior_studies)]):
            if p_study is None:
                continue
            for k, v in p_study.items():
                if k != 'latest_study':
                    continue
                if v['image_path'] in valid_prior_images:
                    continue
                valid_prior_images.append(v['image_path'])
                view_positions.append(f'{v["view_position"]}_{k.split("_")[0]}_prior')
                patient_ids.append(p_patient_id)

    Yields:
        prior_image_path, prior_view_position, prior_patient_id, prior_item
    """
    valid_prior_images = []

    for prior_study, prior_patient_id in zip(prior_studies, patient_ids[:len(prior_studies)]):
        if prior_study is None:
            continue

        for key, prior_item in prior_study.items():
            if key != "latest_study":
                continue

            prior_image_path = prior_item["image_path"]

            if prior_image_path in valid_prior_images:
                continue

            valid_prior_images.append(prior_image_path)

            prior_view_position = f'{prior_item["view_position"]}_{key.split("_")[0]}_prior'

            yield prior_image_path, prior_view_position, prior_patient_id, prior_item
