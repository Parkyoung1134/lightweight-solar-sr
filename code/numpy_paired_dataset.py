import numpy as np
import torch
from torch.utils.data import Dataset
from basicsr.utils.registry import DATASET_REGISTRY

@DATASET_REGISTRY.register()
class NumpyPairedDataset(Dataset):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.hr_data = np.load(opt['dataroot_gt']).astype(np.float32)  # 이미 0~1
        self.lr_data = np.load(opt['dataroot_lq']).astype(np.float32)  # 이미 0~1
        assert len(self.hr_data) == len(self.lr_data)
        self.scale = opt['scale']

        # 안전 가드: 0~1 범위 확인
        eps = 1e-6
        hr_min, hr_max = float(self.hr_data.min()), float(self.hr_data.max())
        lr_min, lr_max = float(self.lr_data.min()), float(self.lr_data.max())
        assert hr_min >= -eps and hr_max <= 1+eps, f"HR not in [0,1]: {hr_min}~{hr_max}"
        assert lr_min >= -eps and lr_max <= 1+eps, f"LR not in [0,1]: {lr_min}~{lr_max}"

    def __getitem__(self, index):
        hr = self.hr_data[index]
        lr = self.lr_data[index]

        # 채널 차원 추가
        if hr.ndim == 2: hr = np.expand_dims(hr, 0)
        if lr.ndim == 2: lr = np.expand_dims(lr, 0)

        # 스케일 검증
        h_gt, w_gt = hr.shape[1], hr.shape[2]
        h_lq, w_lq = lr.shape[1], lr.shape[2]
        if h_gt != h_lq * self.scale or w_gt != w_lq * self.scale:
            raise ValueError(f"Scale mismatches: GT({h_gt},{w_gt}) vs LQ({h_lq},{w_lq}) x{self.scale}")

        # Tensor 변환 (연속 메모리 보장)
        return {
            'gt': torch.from_numpy(np.ascontiguousarray(hr)),
            'lq': torch.from_numpy(np.ascontiguousarray(lr)),
            'gt_path': str(index),
            'lq_path': str(index),
        }

    def __len__(self):
        return len(self.hr_data)
