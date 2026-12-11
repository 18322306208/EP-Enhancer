"""Check dataset and checkpoint class IDs before scoring detections."""

import torch

from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import LOGGER


class EPDetectionValidator(DetectionValidator):
    def __init__(self, *args, align_classes_by_name=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.align_classes_by_name = align_classes_by_name

    def init_metrics(self, model):
        super().init_metrics(model)
        self.dataset_to_checkpoint = None
        # Ultralytics supplies both tables as dictionaries with zero-based integer keys.
        dataset_names = [self.data["names"][i] for i in range(len(self.data["names"]))]
        model_names = [model.names[i] for i in range(len(model.names))]
        dataset_ids = {name: i for i, name in enumerate(dataset_names)}
        model_ids = {name: i for i, name in enumerate(model_names)}
        details = f"Dataset names in ID order: {dataset_names}. Checkpoint names in ID order: {model_names}."
        if len(dataset_ids) != len(dataset_names) or len(model_ids) != len(model_names):
            raise ValueError(f"Class names must be unique to compare class IDs. {details}")
        if dataset_ids.keys() != model_ids.keys():
            raise ValueError(f"The dataset and checkpoint have different class names. {details}")
        if dataset_names == model_names:
            return
        if not self.align_classes_by_name:
            raise ValueError(
                f"Dataset and checkpoint assign different IDs to the same class names. {details} "
                "Pass --align-classes-by-name to translate ground-truth IDs during evaluation."
            )

        permutation = [model_ids[name] for name in dataset_names]
        self.dataset_to_checkpoint = torch.tensor(permutation, dtype=torch.long, device=self.device)
        # Prediction JSON uses the original dataset category IDs; its lookup starts from checkpoint IDs.
        self.class_map = [self.class_map[dataset_ids[name]] for name in model_names]
        pairs = ", ".join(f"{name}: {i} -> {permutation[i]}" for i, name in enumerate(dataset_names))
        LOGGER.info(f"Class alignment (dataset ID -> checkpoint ID): {pairs}")

    def preprocess(self, batch):
        batch = super().preprocess(batch)
        if self.dataset_to_checkpoint is not None:
            labels = batch["cls"]
            batch["cls"] = self.dataset_to_checkpoint[labels.long()].to(labels.dtype)
        return batch
