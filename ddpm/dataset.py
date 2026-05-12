"""Dataset utilities for DDPM"""

from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


class ImageFolderDataset(Dataset):
    """Simple dataset for loading images from a folder"""
    
    def __init__(self, root, image_size=128, transform=None, max_images=None):
        """
        Args:
            root: Root directory containing images
            image_size: Size to resize images to
            transform: Optional transforms to apply
            max_images: Maximum number of images to load
        """
        self.root = Path(root)
        self.image_size = image_size
        
        # Find all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        self.image_paths = [
            p for p in self.root.rglob('*')
            if p.suffix.lower() in image_extensions
        ]
        self.image_paths = sorted(self.image_paths)
        
        if max_images is not None:
            self.image_paths = self.image_paths[:max_images]
        
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {root}")
        
        print(f"Loaded {len(self.image_paths)} images from {root}")
        
        # Default transform
        if transform is None:
            transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ])
        
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception:
            # Return a blank image if loading fails
            img = Image.new('RGB', (self.image_size, self.image_size), (128, 128, 128))
        
        if self.transform is not None:
            img = self.transform(img)
        
        return img
