import os


def enumerated_save_path(save_dir, save_name, extension):
    """
    Return a non-conflicting save path.

    Example:
        ce_class_metrics.csv
        ce_class_metrics_2.csv
        ce_class_metrics_3.csv

    This preserves the original MLRG enumerated_save_path behavior.
    """
    save_path = os.path.join(save_dir, save_name + extension)

    assert "." in extension, "No period in extension."

    if os.path.isfile(save_path):
        count = 2

        while True:
            save_path = os.path.join(save_dir, save_name + "_" + str(count) + extension)
            count += 1

            if not os.path.isfile(save_path):
                break

    return save_path