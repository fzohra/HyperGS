from torch.utils.data import Dataset
from torchvision import transforms
import datasets.video_transforms as video_transforms 
import datasets.volume_transforms as volume_transforms
import datasets
from datasets import register


@register('vidrec_dataset')
class VidrecDataset(Dataset):

    def __init__(self, videoset):
        self.videoset = datasets.make(videoset)
        # self.transform = transforms.Compose([
        #     transforms.Resize(resize),
        #     transforms.CenterCrop(resize),
        #     transforms.ToTensor(),
        # ])

        resize = videoset['args']['resize']

        self.transform = video_transforms.Compose([
            video_transforms.Resize(resize, interpolation='bilinear'),
            video_transforms.CenterCrop(size=(resize, resize)),
            volume_transforms.ClipToTensor(),
            # video_transforms.Normalize(mean=[0.485, 0.456, 0.406],
            #                             std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.videoset)

    def __getitem__(self, idx):
        video, label = self.videoset[idx]
        video = self.transform(video)
        return {'inp': video, 'gt': video, 'label': label} # 'name': name
