"""MLRG Lightning data, training and report-evaluation hooks."""
import time
import torch
import pytorch_lightning as pl
from cxrg.data.dataloader_factory import build_pretrain_dataloader, build_finetune_dataloader
from cxrg.data.legacy_datasets import MimiccxrPretrainDataset, MimiccxrFinetuneDataset
from cxrg.modeling.decoder_inputs import decode_reference_reports
from cxrg.evaluation.finetune_epoch_end import run_finetune_validation_epoch_end, run_finetune_test_epoch_end


class PretrainHooks(pl.LightningModule):

    def setup(self, stage=None):
        """
        https://pytorch-lightning.readthedocs.io/en/stable/common/lightning_module.html#setup
        """
        if stage == 'fit' or stage is None:
            self.train_set = MimiccxrPretrainDataset(self.args, 'train', self.tokenizer)
            self.val_set = MimiccxrPretrainDataset(self.args, 'val', self.tokenizer)
            print(
                "No. of training & validation examples: {} & {}.".format(
                    self.train_set.__len__(), self.val_set.__len__()
                )
            )
            self.mylog.info("No. of training & validation examples: {} & {}.".format(
                self.train_set.__len__(), self.val_set.__len__()))
        if stage == "test" or stage is None:  # fit
            self.test_set = MimiccxrPretrainDataset(self.args, 'test', self.tokenizer)
            print("No. of test examples: {}.".format(self.test_set.__len__()))
            self.mylog.info("No. of test examples: {}.".format(self.test_set.__len__()))

    def train_dataloader(self):
        return build_pretrain_dataloader(
            self.train_set,
            self.args,
            self.image_processor,
            split="train",
        )

    def val_dataloader(self):
        return build_pretrain_dataloader(
            self.val_set,
            self.args,
            self.image_processor,
            split="val",
        )

    def test_dataloader(self):
        return build_pretrain_dataloader(
            self.test_set,
            self.args,
            self.image_processor,
            split="test",
        )

    def training_step(self, batch, batch_idx):
        """
        https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#training-step
        """
        image_ids, images, reports, patient_ids, view_positions = batch
        loss_dict = self(images, reports, patient_ids, view_positions)

        self.log_dict({f'train_step_{k}': v for k, v in loss_dict.items()}, on_step=True, on_epoch=False,
                      batch_size=len(reports),
                      prog_bar=True, sync_dist=True)
        if batch_idx % self.args['print_step'] == 0 or batch_idx + 1 == self.trainer.num_training_batches:
            cur_loss_item = ''
            with torch.no_grad():
                cur_loss_item += ', '.join([f"{k} = {round(v.detach().item(), 2)}" for k, v in loss_dict.items()])
            self.mylog.info(
                f"Epoch {self.current_epoch}, training step {batch_idx}/{self.trainer.num_training_batches}, "
                f"{cur_loss_item}, lr: {self.optimizers().param_groups[0]['lr']}")

        for key, loss in loss_dict.items():
            if f"{key}" in self.train_loss_metric:
                self.train_loss_metric[f"{key}"].update(loss.detach())

        return loss_dict['loss']

    def validation_step(self, batch, batch_idx):
        """
        https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#validation-step
        """
        image_ids, images, reports, patient_ids, view_positions = batch
        loss_dict = self(images, reports, patient_ids, view_positions)

        self.log_dict({f'val_step_{k}': v for k, v in loss_dict.items()}, on_epoch=False, on_step=True,
                      batch_size=len(reports),
                      prog_bar=True, sync_dist=True)

        if batch_idx % self.args['print_step'] == 0 or batch_idx + 1 == self.trainer.num_val_batches[0]:
            cur_loss_item = ''
            with torch.no_grad():
                cur_loss_item += ', '.join([f"{k} = {round(v.detach().item(), 2)}" for k, v in loss_dict.items()])
            self.mylog.info(
                f"Epoch {self.current_epoch}, validation step {batch_idx}/{self.trainer.num_val_batches[0]}, "
                f"{cur_loss_item}, lr: {self.optimizers().param_groups[0]['lr']}")

        for key, loss in loss_dict.items():
            if f"{key}" in self.val_loss_metric:
                self.val_loss_metric[f"{key}"].update(loss)

    def on_train_epoch_end(self):
        cur_all_loss = {}
        for key, metric in self.train_loss_metric.items():
            avg_metric = metric.compute()
            metric.reset()
            cur_all_loss[key] = avg_metric
        self.log_dict({f'train_epoch_{k}': v for k, v in cur_all_loss.items()}, on_epoch=True,
                      on_step=False, prog_bar=True)

        cur_loss_item = ', '.join([f"{k} = {round(v.item(), 2)}" for k, v in cur_all_loss.items()])
        self.mylog.info(
            f"Epoch {self.current_epoch}, Training is over, "
            f"{cur_loss_item}, lr: {self.optimizers().param_groups[0]['lr']}"
            "\n###############################################################"
        )

    def on_validation_epoch_end(self):
        """
        https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#on-validation-epoch-end
        """
        cur_all_loss = {}
        for key, metric in self.val_loss_metric.items():
            avg_metric = metric.compute()
            metric.reset()
            cur_all_loss[key] = avg_metric
        self.log_dict({f'val_epoch_{k}': v for k, v in cur_all_loss.items()}, on_epoch=True, on_step=False, prog_bar=True)

        if cur_all_loss['loss'] < self.val_min_losses["loss"]:
            self.val_min_losses = {**cur_all_loss, "epoch": self.current_epoch}

        cur_loss_item = ', '.join([f"{k} = {round(v.item(), 2)}" for k, v in cur_all_loss.items()])
        best_loss_item = ', '.join([f"{k} = {v}" for k, v in self.val_min_losses.items()])
        self.mylog.info(
            "###############################################################\n"
            f"Epoch {self.current_epoch}, Validation is over, current val loss:"
            f"{cur_loss_item}, lr: {self.optimizers().param_groups[0]['lr']}\n"
            f"best validation loss: {best_loss_item}\n"
        )

class FinetuneHooks(pl.LightningModule):

    def setup(self, stage=None):
        """
        https://pytorch-lightning.readthedocs.io/en/stable/common/lightning_module.html#setup
        """
        if stage == 'fit' or stage is None:
            self.train_set = MimiccxrFinetuneDataset(self.args, 'train', self.tokenizer)
            self.val_set = MimiccxrFinetuneDataset(self.args, 'val', self.tokenizer)
            print(
                "No. of training & validation examples: {} & {}.".format(
                    self.train_set.__len__(), self.val_set.__len__()
                )
            )
            self.mylog.info("No. of training & validation examples: {} & {}.".format(
                self.train_set.__len__(), self.val_set.__len__()))
        if stage == "test" or stage is None:  # fit
            self.test_set = MimiccxrFinetuneDataset(
                self.args, self.args.get("inference_split", "test"), self.tokenizer)
            print("No. of test examples: {}.".format(self.test_set.__len__()))
            self.mylog.info("No. of test examples: {}.".format(self.test_set.__len__()))

    def train_dataloader(self):
        return build_finetune_dataloader(
            self.train_set,
            self.args,
            self.image_processor,
            split="train",
        )

    def val_dataloader(self):
        return build_finetune_dataloader(
            self.val_set,
            self.args,
            self.image_processor,
            split="val",
        )

    def test_dataloader(self):
        return build_finetune_dataloader(
            self.test_set,
            self.args,
            self.image_processor,
            split="test",
        )

    def obtain_reference_reports(self, text):
        return decode_reference_reports(
            self.tokenizer,
            text,
            max_length=self.args["max_length"],
        )

    def training_step(self, batch, batch_idx):
        """
        https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#training-step
        """
        image_ids, images, reports, patient_ids, view_positions, indications, prior_reports = batch
        loss = self(images, patient_ids, view_positions, indications, prior_reports, reports=reports, mode='train')

        self.log_dict({'lm_loss': loss}, on_step=True, on_epoch=True, batch_size=len(reports),
                      prog_bar=True, sync_dist=True)
        self.train_loss_metric.update(loss)
        if batch_idx % self.args['print_step'] == 0 or batch_idx + 1 == self.trainer.num_training_batches:
            self.mylog.info(
                f"Epoch {self.current_epoch}, training step {batch_idx}/{self.trainer.num_training_batches}, "
                f"{loss.detach().item()}, lr: {self.optimizers().param_groups[0]['lr']},"
                f"{self.optimizers().param_groups[1]['lr']}")
        return loss

    def validation_step(self, batch, batch_idx):
        """
        https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#validation-step
        """
        image_ids, images, reports, patient_ids, view_positions, indications, prior_reports = batch
        generated_reports = self(images, patient_ids, view_positions, indications, prior_reports,
                                 reports=None, mode='sample')
        generated_reports = [text if len(text) > 0 else "..." for text in generated_reports]
        reference_reports = self.obtain_reference_reports(reports)  # remove special tokens

        if batch_idx % self.args['print_step'] == 0 or batch_idx + 1 == self.trainer.num_val_batches[0]:
            self.mylog.info(
                f"Epoch {self.current_epoch}, validation step {batch_idx}/{self.trainer.num_val_batches[0]}")

        self.val_report_logger.update(generated_reports, dicom_ids=image_ids, labels=reference_reports)

        self.val_f1chexbert_metrics.update(generated_reports, reference_reports, ids=image_ids)
        self.val_coco_metrics.update(generated_reports, reference_reports, ids=image_ids)
        self.val_radgraph_metrics.update(generated_reports, reference_reports, ids=image_ids)

    def test_step(self, batch, batch_idx):
        """
        https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#test-step
        """
        image_ids, images, reports, patient_ids, view_positions, indications, prior_reports = batch
        start = time.time()
        generated_reports = self(images, patient_ids, view_positions, indications, prior_reports,
                                 reports=None, mode='sample')
        end = time.time()
        self.time_sum += end - start
        reference_reports = self.obtain_reference_reports(reports)  # remove special tokens

        if batch_idx % self.args['print_step'] == 0 or batch_idx + 1 == self.trainer.num_test_batches[0]:
            self.mylog.info(
                f"Testing step {batch_idx}/{self.trainer.num_test_batches[0]}")

        self.test_report_logger.update(generated_reports, dicom_ids=image_ids, labels=reference_reports)
        self.test_f1chexbert_metrics.update(generated_reports, reference_reports, ids=image_ids)
        self.test_coco_metrics.update(generated_reports, reference_reports, ids=image_ids)
        self.test_radgraph_metrics.update(generated_reports, reference_reports, ids=image_ids)

    def on_train_epoch_end(self):
        epoch_loss = self.train_loss_metric.compute()
        self.train_loss_metric.reset()
        self.mylog.info(
            f"Epoch {self.current_epoch}, Training is over, "
            f"epoch lm_loss = {epoch_loss}, lr: {self.optimizers().param_groups[0]['lr']}, "
            f"{self.optimizers().param_groups[1]['lr']}"
            "\n###############################################################"
        )

    def on_validation_epoch_end(self):
        self.val_best_scores = run_finetune_validation_epoch_end(
            self.current_epoch,
            self.args,
            self.val_report_logger,
            self.val_radgraph_metrics,
            self.val_f1chexbert_metrics,
            self.val_coco_metrics,
            self.val_best_scores,
            self.log_dict,
            self.mylog,
        )

    def on_test_epoch_end(self):
        run_finetune_test_epoch_end(
            self.current_epoch,
            self.time_sum,
            self.test_set,
            self.test_report_logger,
            self.test_radgraph_metrics,
            self.test_f1chexbert_metrics,
            self.test_coco_metrics,
            self.log_dict,
            self.mylog,
        )
