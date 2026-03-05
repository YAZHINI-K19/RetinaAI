import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch

class DRIVEDataset(Dataset):
    def __init__(self, root_dir, is_train=True, transform=None):
        self.root_dir = root_dir
        self.is_train = is_train
        self.transform = transform
        
        if self.is_train:
            self.image_dir = os.path.join(root_dir, 'training', 'images')
            self.mask_dir = os.path.join(root_dir, 'training', '1st_manual')
        else:
            self.image_dir = os.path.join(root_dir, 'test', 'images')
            # Test set relies on masks, but let's assume no mask for pure inference
            self.mask_dir = None
            
        self.images = sorted(os.listdir(self.image_dir))
        
        if self.mask_dir is not None and os.path.exists(self.mask_dir):
            self.masks = sorted(os.listdir(self.mask_dir))
        else:
            self.masks = None

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        image = Image.open(img_path).convert("RGB")
        
        if self.masks is not None:
            mask_path = os.path.join(self.mask_dir, self.masks[idx])
            mask = Image.open(mask_path).convert("L")
        else:
            mask = Image.new("L", image.size) # Dummy mask for test mode

        if self.transform:
            image, mask = self.transform(image, mask)
        else:
            # Default transformation to multiple of 32 for UNet
            resize = transforms.Resize((512, 512))
            to_tensor = transforms.ToTensor()
            
            image = to_tensor(resize(image))
            mask = to_tensor(resize(mask))
            mask = (mask > 0.5).float()
            
        return image, mask

class JointTransform:
    def __init__(self, img_size=(512, 512)):
        self.resize = transforms.Resize(img_size)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225])
        
    def __call__(self, image, mask):
        image = self.resize(image)
        mask = self.resize(mask)
        
        image = self.to_tensor(image)
        image = self.normalize(image)
        
        mask = self.to_tensor(mask)
        mask = (mask > 0.5).float() # Threshold to make it strictly binary
        
        return image, mask
