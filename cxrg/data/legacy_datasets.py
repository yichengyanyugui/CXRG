import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from cxrg.data.annotation import load_pretrain_split_items, load_finetune_split_items
from cxrg.data.example_builder import build_pretrain_examples, build_finetune_examples
from cxrg.data.image_loading import load_processed_image
from cxrg.data.current_image_context import collect_current_and_multiview_images
from cxrg.data.prior_context import iter_unique_latest_prior_scans
from cxrg.data.prior_report import build_prior_reports_and_indications

class PretrainBaseDataset(Dataset):  # finetune and inference phase
    def __init__(self, args, split, tokenizer=None):
        ann = load_pretrain_split_items(args, split)
        self.examples = build_pretrain_examples(args, ann)

    def __len__(self):
        return len(self.examples)


class MimiccxrPretrainDataset(PretrainBaseDataset):
    def __getitem__(self, idx):
        example = self.examples[idx]
        image_id = example['id']
        sample = (image_id, example['anchor_scan'], example['auxiliary_references'],
                  example['report'], example['prior_study'])
        return sample


class FinetuneBaseDataset(Dataset):  # finetune and inference phase
    def __init__(self, args, split, tokenizer=None):
        ann = load_finetune_split_items(args, split)
        self.examples = build_finetune_examples(args, ann)

    def __len__(self):
        return len(self.examples)


class MimiccxrFinetuneDataset(FinetuneBaseDataset):
    def __getitem__(self, idx):
        example = self.examples[idx]
        sample = (example['id'], example['anchor_scan'], example['auxiliary_references'],
                  example['report'], example['indication'], example['prior_study'])
        return sample


class PretrainDinov2CollateFn:
    def __init__(self, image_dir, processor, is_multiview_learning, is_prior_scan):
        self.image_dir = image_dir
        self.processor = processor
        self.is_multiview_learning = is_multiview_learning
        self.is_prior_scan = is_prior_scan

    def __call__(self, data):
        # note that images is tuple(list, list)
        image_ids, anchor_scans, auxiliary_scans, reports, prior_studies = zip(*data)

        # images
        images, view_positions, patient_ids, patient_info = collect_current_and_multiview_images(
            anchor_scans,
            auxiliary_scans,
            self.image_dir,
            self.processor,
            self.is_multiview_learning,
        )

        # record the number of radiographs for each patient; determine current/prior images
        # 3. preprocess prior images
        if self.is_prior_scan:
            for prior_image_path, prior_view_position, prior_patient_id, _ in iter_unique_latest_prior_scans(
                prior_studies,
                patient_ids,
            ):
                view_positions.append(prior_view_position)

                # add image info
                ## global image patches
                image = load_processed_image(self.image_dir, prior_image_path, self.processor)
                images.append(image)
                patient_ids.append(prior_patient_id)

        images = torch.cat(images, dim=0)  # (image_num, 3, 518, 518)
        patient_ids = np.array(patient_ids)
        view_positions = np.array(view_positions)
        # view_position record the view_position of each radiographs, and the prior images are "prior"
        return image_ids, images, list(reports), patient_ids, view_positions


class FinetuneDinov2CollateFn:
    def __init__(self, args, processor):
        self.processor = processor
        self.args = args

    def __call__(self, data):
        image_ids, anchor_scans, auxiliary_scans, reports, indications, prior_scans = zip(*data)
        # images
        images, view_positions, patient_ids, patient_info = collect_current_and_multiview_images(
            anchor_scans,
            auxiliary_scans,
            self.args["images_dir"],
            self.processor,
            self.args["is_multiview_learning"],
        )

        # record the number of radiographs for each patient; determine current/prior images
        # 3. preprocess prior images
        if self.args['is_prior_scan']:
            for prior_image_path, prior_view_position, prior_patient_id, _ in iter_unique_latest_prior_scans(
                prior_scans,
                patient_ids,
            ):
                view_positions.append(prior_view_position)

                # add image info
                ## global image patches
                image = load_processed_image(self.args['images_dir'], prior_image_path, self.processor)
                images.append(image)
                patient_ids.append(prior_patient_id)

        prior_reports, indications = build_prior_reports_and_indications(
            self.args,
            prior_scans,
            patient_ids,
            indications,
        )
        images = torch.cat(images, dim=0)  # (image_num+1*batch_size, 5, 3, 518, 518)
        patient_ids = np.array(patient_ids)
        view_positions = np.array(view_positions)
        # view_position record the view_position of each radiographs, and the prior images are "prior"
        return image_ids, images, list(reports), patient_ids, view_positions, indications, prior_reports

