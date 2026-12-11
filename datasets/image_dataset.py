import os
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from datasets import register


@register("base_image_dataset")
class BaseImageDataset(Dataset):

    def __init__(
        self,
        anno_path,
        num_frm_input=1,
        resize=256,
        crop_size=None,
        **kwargs,
    ):
        self.anno_path = anno_path
        self.num_frm_input = num_frm_input
        self.resize = resize
        if crop_size is None:
            crop_size = (resize, resize)
        else:
            crop_size = tuple(crop_size)
        self.crop_size = crop_size

        # To be populated by subclasses
        self.dataset_samples = []

        # Setup transforms
        self.transform = transforms.Compose(
            [
                transforms.Resize(resize),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
            ]
        )

        self._load_annotations()

    def _load_annotations(self):
        cleaned = pd.read_csv(self.anno_path, header=None, delimiter=",")
        video_folders = list(cleaned.values[:, 0])

        all_image_paths = []
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}
        for folder in video_folders:
            files = os.listdir(folder)
            image_files = [f for f in files if os.path.splitext(f)[1].lower() in image_extensions]
            image_files.sort()
            image_paths = [os.path.join(folder, f) for f in image_files]
            all_image_paths.append(image_paths)

        self.dataset_samples = self._process_video_folders(all_image_paths)

    def _process_video_folders(self, all_image_paths):
        image_groups = []
        n = self.num_frm_input
        for paths in all_image_paths:
            # Pad to make length divisible by n
            remainder = len(paths) % n
            if remainder:
                paths += [paths[-1]] * (n - remainder)
                print(
                    f"Padded {n - remainder} images to folder {os.path.dirname(paths[0])} to make length divisible by {n}."
                )
            # Split into groups
            image_groups += [paths[i : i + n] for i in range(0, len(paths), n)]
        return image_groups

    def __len__(self):
        return len(self.dataset_samples)

    def __getitem__(self, idx):
        x = [self.transform(Image.open(p).convert("RGB")) for p in self.dataset_samples[idx]]
        x = torch.stack(x, dim=1)  # (C, T, H, W)
        return {"inp": x, "gt": x}