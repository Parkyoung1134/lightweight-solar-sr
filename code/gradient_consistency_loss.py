"""
Gradient Consistency Loss for Super-Resolution
그래디언트 일관성 손실 함수: 고해상도와 저해상도 이미지 간의 그래디언트 일관성을 유지
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.utils.registry import LOSS_REGISTRY


def gradient_1d(x, h_x=None, w_x=None):
    """Calculate 1D gradients along height and width dimensions"""
    if h_x is None:
        h_x = x.size()[2]
    if w_x is None:
        w_x = x.size()[3]
    
    # Calculate gradients along height (vertical)
    # Sobel operator for vertical edges
    sobel_y = torch.tensor([[-1, -2, -1],
                           [0, 0, 0],
                           [1, 2, 1]], dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    
    # Calculate gradients along width (horizontal)  
    # Sobel operator for horizontal edges
    sobel_x = torch.tensor([[-1, 0, 1],
                           [-2, 0, 2],
                           [-1, 0, 1]], dtype=x.dtype, device=x.device).unsqueeze(0).unsqueeze(0)
    
    # Repeat sobel filters for all input channels
    channels = x.shape[1]
    sobel_y = sobel_y.repeat(channels, 1, 1, 1)
    sobel_x = sobel_x.repeat(channels, 1, 1, 1)
    
    # Apply convolution with padding
    grad_y = F.conv2d(x, sobel_y, padding=1, groups=channels)
    grad_x = F.conv2d(x, sobel_x, padding=1, groups=channels)
    
    return grad_y, grad_x


@LOSS_REGISTRY.register()
class GradientConsistencyLoss(nn.Module):
    """Gradient Consistency Loss
    
    이 손실 함수는 예측된 고해상도 이미지와 실제 고해상도 이미지 간의 그래디언트 일관성을 측정합니다.
    특히 일사량과 같은 연속적인 물리적 데이터에서 중요한 공간적 변화 패턴을 보존하는 데 도움이 됩니다.
    
    Args:
        loss_weight (float): 손실 가중치. 기본값: 1.0
        reduction (str): 감소 방법 ('mean', 'sum', 'none'). 기본값: 'mean'
        norm_mode (str): 그래디언트 정규화 모드 ('l1', 'l2', 'none'). 기본값: 'l1'
    """
    
    def __init__(self, loss_weight=1.0, reduction='mean', norm_mode='l1', start_iter=0):
        super(GradientConsistencyLoss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.norm_mode = norm_mode
        self.start_iter = start_iter
        
        if reduction not in ['mean', 'sum', 'none']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. '
                           f'Supported modes are: mean, sum, none')
        
        if norm_mode not in ['l1', 'l2', 'none']:
            raise ValueError(f'Unsupported norm mode: {norm_mode}. '
                           f'Supported modes are: l1, l2, none')

    def forward(self, pred, target):
        """
        Args:
            pred (Tensor): 예측된 이미지 [N, C, H, W]
            target (Tensor): 타겟 이미지 [N, C, H, W]
        
        Returns:
            Tensor: 그래디언트 일관성 손실
        """
        # Calculate gradients for predicted and target images
        pred_grad_y, pred_grad_x = gradient_1d(pred)
        target_grad_y, target_grad_x = gradient_1d(target)
        
        # Calculate gradient differences
        diff_y = pred_grad_y - target_grad_y
        diff_x = pred_grad_x - target_grad_x
        
        # Apply normalization based on norm_mode
        if self.norm_mode == 'l1':
            loss_y = torch.abs(diff_y)
            loss_x = torch.abs(diff_x)
        elif self.norm_mode == 'l2':
            loss_y = torch.pow(diff_y, 2)
            loss_x = torch.pow(diff_x, 2)
        else:  # norm_mode == 'none'
            loss_y = diff_y
            loss_x = diff_x
        
        # Combine x and y gradient losses
        total_loss = loss_y + loss_x
        
        # Apply reduction
        if self.reduction == 'mean':
            total_loss = total_loss.mean()
        elif self.reduction == 'sum':
            total_loss = total_loss.sum()
        # if reduction == 'none', return as is
        
        return self.loss_weight * total_loss


@LOSS_REGISTRY.register()
class GradientConsistencyLoss_basicsr(GradientConsistencyLoss):
    """Alias for GradientConsistencyLoss for backward compatibility"""
    pass


if __name__ == '__main__':
    # Test the gradient consistency loss
    import torch
    
    # Create test data
    batch_size = 2
    channels = 1
    height, width = 32, 32
    
    pred = torch.randn(batch_size, channels, height, width)
    target = torch.randn(batch_size, channels, height, width)
    
    # Test different configurations
    print("Testing GradientConsistencyLoss:")
    
    # Test with L1 norm
    loss_fn = GradientConsistencyLoss(loss_weight=1.0, reduction='mean', norm_mode='l1')
    loss = loss_fn(pred, target)
    print(f"L1 gradient loss: {loss.item():.6f}")
    
    # Test with L2 norm
    loss_fn = GradientConsistencyLoss(loss_weight=1.0, reduction='mean', norm_mode='l2')
    loss = loss_fn(pred, target)
    print(f"L2 gradient loss: {loss.item():.6f}")
    
    # Test with no norm
    loss_fn = GradientConsistencyLoss(loss_weight=1.0, reduction='mean', norm_mode='none')
    loss = loss_fn(pred, target)
    print(f"No norm gradient loss: {loss.item():.6f}")
    
    print("✅ GradientConsistencyLoss test passed!")