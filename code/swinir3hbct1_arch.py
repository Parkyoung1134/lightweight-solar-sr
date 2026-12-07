import torch
import torch.nn as nn
from typing import List, Tuple, Optional

from basicsr.utils.registry import ARCH_REGISTRY
from .swinir_arch import (
    SwinTransformerBlock, PatchEmbed, PatchUnEmbed,
    Upsample, RSTB, trunc_normal_
)

# =========================================================
# 0) 공용 유틸: Learnable Gate(시그모이드 게이트), 초경량 ECA
# =========================================================
class Gate(nn.Module):
    """Learnable residual gate: y = sigmoid(logit) * x"""
    def __init__(self, init: float = 0.5):
        super().__init__()
        init = float(min(max(init, 1e-6), 1 - 1e-6))  # 안전한 범위
        self.logit = nn.Parameter(torch.logit(torch.tensor(init, dtype=torch.float32)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logit) * x


class ECA(nn.Module):
    """
    Extremely lightweight Channel Attention (1D conv on pooled channel vector)
    게이트를 내부에 포함해서 아주 약하게 주입하도록 구성
    """
    def __init__(self, c: int, k: int = 3, init_scale: float = 0.2):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)          # (B,C,1,1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.gate = Gate(init=init_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.pool(x)                              # (B,C,1,1)
        y = self.conv(y.squeeze(-1).transpose(1, 2))  # (B,1,C)
        y = self.sigmoid(y).transpose(1, 2).unsqueeze(-1)  # (B,C,1,1)
        return x + self.gate(x * y)  # 아주 약하게 채널 주의 보정


# =========================================================
# 1) ESA(+skip) with learnable gate + optional ECA, ReLU→SiLU
# =========================================================
class EnhancedSpatialAttention_WithSkip_Combo(nn.Module):
    """
    ESA with Skip Connections + Learnable Gate
    - LayerNorm 없음
    - 활성: ReLU → SiLU로 변경(상단부 기울기 보존)
    - 분기 주입은 게이트가 학습하도록 설계
    - ESA 후에 초경량 ECA로 전역 통계 약보정 (게이트 포함)
    """
    def __init__(self, n_feats: int, conv=nn.Conv2d,
                 res_scale: float = 0.5,
                 use_eca: bool = True,
                 eca_k: int = 3,
                 eca_init: float = 0.2):
        super().__init__()
        f = n_feats // 4
        self.conv1 = conv(n_feats, f, kernel_size=1)
        self.conv_f = conv(f, f, kernel_size=1)
        self.conv_max = conv(f, f, kernel_size=3, padding=1)
        self.conv2 = conv(f, f, kernel_size=3, stride=2, padding=0)
        self.conv3 = conv(f, f, kernel_size=3, padding=1)
        self.conv3_ = conv(f, f, kernel_size=3, padding=1)
        self.conv4 = conv(f, n_feats, kernel_size=1)

        self.sigmoid = nn.Sigmoid()
        self.act = nn.SiLU(inplace=True)   # ReLU -> SiLU

        self.skip_conv = conv(n_feats, n_feats, kernel_size=1)

        # Learnable gate(기존 res_scale을 초기값으로)
        self.gate = Gate(init=res_scale)

        # Optional ECA(게이트 포함, 아주 약하게)
        self.eca = ECA(n_feats, k=eca_k, init_scale=eca_init) if use_eca else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        c1_ = self.conv1(x)
        c1 = self.conv2(c1_)
        v_max = torch.nn.functional.max_pool2d(c1, kernel_size=7, stride=3)

        v_range = self.act(self.conv_max(v_max))
        c3 = self.act(self.conv3(v_range))
        c3 = self.conv3_(c3)

        # upsample back to original spatial size
        c3 = torch.nn.functional.interpolate(
            c3, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False
        )
        cf = self.conv_f(c1_)
        c4 = self.conv4(c3 + cf)
        m = self.sigmoid(c4)

        esa_out = x * m
        skip_out = self.skip_conv(identity)
        fused = esa_out + skip_out

        if self.eca is not None:
            fused = self.eca(fused)

        return identity + self.gate(fused)


# =========================================================
# 2) Swin×3 (+ Local high-freq injection w/ mixed dilation & gate)
# =========================================================
class STB_3STL_Original_Combo(nn.Module):
    """
    - Original SwinTransformerBlock × 3
    - Local injection: depthwise 3×3 (dilation 1 & 2 병렬 혼합) + learnable gate
      * 초기 게이트 강도는 local_scale을 사용(기본 0=OFF)
    """
    def __init__(self,
                 dim: int,
                 input_resolution: Tuple[int, int],
                 num_heads: int,
                 window_size: int = 8,
                 mlp_ratio: float = 4.,
                 qkv_bias: bool = True,
                 qk_scale=None,
                 drop: float = 0.,
                 attn_drop: float = 0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 local_scale: float = 0.0):
        super().__init__()
        dp = drop_path if isinstance(drop_path, list) else [drop_path] * 3
        self.layers = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, input_resolution=input_resolution, num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if i % 2 == 0 else window_size // 2,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop, drop_path=dp[i],
                act_layer=act_layer, norm_layer=norm_layer
            ) for i in range(3)
        ])

        # mixed-dilation depthwise convs (병렬)
        self.local_dw1 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, dilation=1)
        self.local_dw2 = nn.Conv2d(dim, dim, 3, 1, 2, groups=dim, dilation=2)

        # learnable gate for local injection (0이면 사실상 OFF)
        self.local_gate = Gate(init=local_scale) if local_scale > 0 else None

        self.input_resolution = input_resolution
        self.dim = dim

    @staticmethod
    def _seq2img(x: torch.Tensor, x_size: Tuple[int, int]) -> torch.Tensor:
        B, L, C = x.shape
        H, W = x_size
        assert L == H * W, f"L({L}) != H*W({H}*{W})"
        return x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def _img2seq(x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        return x.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)

    def forward(self, x: torch.Tensor, x_size: Tuple[int, int]) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, x_size)
            if self.local_gate is not None:  # 아주 약한 local 주입
                xs = self._seq2img(x, x_size)
                inj = 0.5 * (self.local_dw1(xs) + self.local_dw2(xs))
                xs = xs + self.local_gate(inj)
                x = self._img2seq(xs)
        return x


# =========================================================
# 3) HBCT block: 왕복 1회 제거(토큰↔이미지 최소화) + ESA/Local 게이트
# =========================================================
class HBCT_SkipChannel(nn.Module):
    """
    ESA(+skip, +gate, +optional ECA) → Swin×3(+local +gate) → Conv(+skip)  → residual to token
    * 채널 어텐션은 ECA(초경량, 게이트 포함)만 선택적 사용
    * 토큰↔이미지 왕복을 1회로 축소하여 정보 손실/편향을 완화
    """
    def __init__(self,
                 dim: int,
                 input_resolution: Tuple[int, int],
                 num_heads: int,
                 window_size: int = 8,
                 mlp_ratio: float = 4.,
                 qkv_bias: bool = True,
                 qk_scale=None,
                 drop: float = 0.,
                 attn_drop: float = 0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 img_size: int = 224,
                 patch_size: int = 1,
                 esa_res_scale: float = 0.5,
                 local_scale: float = 0.0,
                 use_eca_in_esa: bool = True,
                 eca_k: int = 3,
                 eca_init: float = 0.2):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution

        self.esa_with_skip = EnhancedSpatialAttention_WithSkip_Combo(
            dim, res_scale=esa_res_scale, use_eca=use_eca_in_esa,
            eca_k=eca_k, eca_init=eca_init
        )
        self.stb_3stl = STB_3STL_Original_Combo(
            dim=dim, input_resolution=input_resolution, num_heads=num_heads,
            window_size=window_size, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
            qk_scale=qk_scale, drop=drop, attn_drop=attn_drop, drop_path=drop_path,
            act_layer=act_layer, norm_layer=norm_layer, local_scale=local_scale
        )

        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        self.conv_skip = nn.Conv2d(dim, dim, 1, 1, 0)

        # token<->image converters
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                      in_chans=0, embed_dim=dim, norm_layer=None)
        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=patch_size,
                                          in_chans=0, embed_dim=dim, norm_layer=None)

    def forward(self, x: torch.Tensor, x_size: Tuple[int, int]) -> torch.Tensor:
        id_tok = x

        # ① 토큰→이미지: ESA로 공간주의/저역 보정 (이미지 공간)
        xs = self.patch_unembed(x, x_size)
        xs = self.esa_with_skip(xs)

        # ② 이미지→토큰: 이후는 토큰 공간에서 일관 처리
        x = self.patch_embed(xs)

        # ③ Swin×3 (+ optional local injection with gate)
        x = self.stb_3stl(x, x_size)

        # ④ 한 번만 이미지로 나갔다가 Conv(+skip)으로 정리
        xs = self.patch_unembed(x, x_size)
        xs = self.conv(xs) + self.conv_skip(xs)

        # ⑤ 최종 토큰으로 복귀 + 잔차
        x = self.patch_embed(xs) + id_tok
        return x


# =========================================================
# 4) 최상위 네트워크 (이 버전: RSTB×3 + HBCT×1)
# =========================================================
@ARCH_REGISTRY.register()
class SwinIRR3HBCT1(nn.Module):
    """
    V1: RSTB × 3 (stage1~3) + HBCT × 1 (stage4)
    - 바디는 4-stage로 유지
    - detail branch: SiLU + learnable Gate
    - 업샘플러: pixelshuffle
    """
    def __init__(self,
                 img_size: int = 40,
                 patch_size: int = 1,
                 in_chans: int = 1,
                 embed_dim: int = 144,
                 depths: List[int] = [6, 6, 6, 6],
                 num_heads: List[int] = [6, 6, 6, 6],
                 window_size: int = 8,
                 mlp_ratio: float = 2.,
                 qkv_bias: bool = True,
                 qk_scale=None,
                 drop_rate: float = 0.,
                 attn_drop_rate: float = 0.,
                 drop_path_rate: float = 0.0,
                 norm_layer=nn.LayerNorm,
                 ape: bool = False,
                 patch_norm: bool = True,
                 use_checkpoint: bool = False,
                 upscale: int = 5,
                 img_range: float = 1.0,
                 upsampler: str = 'pixelshuffle',
                 resi_connection: str = '1conv',
                 # knobs (게이트 초기값)
                 local_scale: float = 0.0,
                 esa_res_scale: float = 0.5,
                 detail_scale: float = 0.3,
                 out_clip: bool = True,
                 # ESA 내부 ECA 관련
                 use_eca_in_esa: bool = True,
                 eca_k: int = 3,
                 eca_init: float = 0.2,
                 **kwargs):
        super().__init__()

        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64

        self.img_range = img_range
        self.mean = torch.zeros(1, num_in_ch, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        self.window_size = window_size
        self.out_clip = bool(out_clip)

        # shallow
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # tokenizer
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size,
            in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if patch_norm else None)
        patches_resolution = self.patch_embed.patches_resolution
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size,
            in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if patch_norm else None)

        # absolute pos (optional)
        self.ape = ape
        if self.ape:
            num_patches = self.patch_embed.num_patches
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # ---------------------------
        # body: RSTB×3 (stage0~2) + HBCT×1 (stage3)
        # ---------------------------
        self.layers = nn.ModuleList()
        for i in range(len(depths)):
            if i < 3:
                layer = RSTB(
                    dim=embed_dim,
                    input_resolution=(patches_resolution[0], patches_resolution[1]),
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias, qk_scale=qk_scale,
                    drop=drop_rate, attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                    norm_layer=norm_layer, downsample=None,
                    use_checkpoint=use_checkpoint,
                    img_size=img_size, patch_size=patch_size,
                    resi_connection=resi_connection
                )
            else:  # i == 3
                layer = HBCT_SkipChannel(
                    dim=embed_dim,
                    input_resolution=(patches_resolution[0], patches_resolution[1]),
                    num_heads=num_heads[i],
                    window_size=window_size,
                    mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                    drop=drop_rate, attn_drop=attn_drop_rate,
                    drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                    act_layer=nn.GELU, norm_layer=norm_layer,
                    img_size=img_size, patch_size=patch_size,
                    esa_res_scale=esa_res_scale,
                    local_scale=local_scale,
                    use_eca_in_esa=use_eca_in_esa,
                    eca_k=eca_k,
                    eca_init=eca_init
                )
            self.layers.append(layer)

        self.norm = norm_layer(embed_dim)

        # after-body conv
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        else:
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1),
            )

        # detail branch (SiLU) + learnable gate
        self.detail_enhancement = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim // 2, embed_dim // 2, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim // 2, embed_dim, 1, 1, 0),
        )
        self.detail_gate: Optional[Gate] = Gate(init=detail_scale) if detail_scale > 0 else None

        # upsampler
        if upsampler == 'pixelshuffle':
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                nn.LeakyReLU(inplace=True)
            )
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    # init
    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # features
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        for layer in self.layers:
            x = layer(x, x_size)
        x = self.norm(x)
        x = self.patch_unembed(x, x_size)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2:]
        x = self.check_image_size(x)

        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        x = self.conv_first(x)
        body = self.forward_features(x)
        body = self.conv_after_body(body) + x

        # detail branch: gated residual (초기값이 0에 가깝다면 사실상 OFF)
        if self.detail_gate is not None:
            body = body + self.detail_gate(self.detail_enhancement(body))

        x = self.conv_before_upsample(body)
        x = self.conv_last(self.upsample(x))

        x = x / self.img_range + self.mean
        if self.out_clip:
            x = x.clamp(0.0, 1.0)
        return x[:, :, :H * self.upscale, :W * self.upscale]

    def check_image_size(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        return torch.nn.functional.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')

# Additional manual registration for alternative names
ARCH_REGISTRY._do_register('swinirr3hbct1', SwinIRR3HBCT1)


# =========================================================
# 4') 최상위 네트워크 (이 버전: RSTB×4, HBCT 사용 안 함)
# =========================================================
@ARCH_REGISTRY.register()
class SwinIRR4RSTB(nn.Module):
    """
    RSTB × 4 (stage1~4), HBCT 미사용
    - 바디는 4-stage 모두 RSTB
    - detail branch: SiLU + learnable Gate (동일 유지)
    - 업샘플러: pixelshuffle (동일 유지)
    """
    def __init__(self,
                 img_size: int = 40,
                 patch_size: int = 1,
                 in_chans: int = 1,
                 embed_dim: int = 144,
                 depths: List[int] = [6, 6, 6, 6],
                 num_heads: List[int] = [6, 6, 6, 6],
                 window_size: int = 8,
                 mlp_ratio: float = 2.,
                 qkv_bias: bool = True,
                 qk_scale=None,
                 drop_rate: float = 0.,
                 attn_drop_rate: float = 0.,
                 drop_path_rate: float = 0.0,
                 norm_layer=nn.LayerNorm,
                 ape: bool = False,
                 patch_norm: bool = True,
                 use_checkpoint: bool = False,
                 upscale: int = 5,
                 img_range: float = 1.0,
                 upsampler: str = 'pixelshuffle',
                 resi_connection: str = '1conv',
                 # 아래 세 파라미터는 호환성 유지용(이 버전에선 사용하지 않음)
                 local_scale: float = 0.0,
                 esa_res_scale: float = 0.5,
                 detail_scale: float = 0.3,
                 out_clip: bool = True,
                 # ECA 관련도 호환성 유지용(미사용)
                 use_eca_in_esa: bool = True,
                 eca_k: int = 3,
                 eca_init: float = 0.2,
                 **kwargs):
        super().__init__()

        num_in_ch = in_chans
        num_out_ch = in_chans
        num_feat = 64

        self.img_range = img_range
        self.mean = torch.zeros(1, num_in_ch, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        self.window_size = window_size
        self.out_clip = bool(out_clip)

        # shallow
        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)

        # tokenizer
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size,
            in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if patch_norm else None)
        patches_resolution = self.patch_embed.patches_resolution
        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size,
            in_chans=embed_dim, embed_dim=embed_dim,
            norm_layer=norm_layer if patch_norm else None)

        # absolute pos (optional)
        self.ape = ape
        if self.ape:
            num_patches = self.patch_embed.num_patches
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # ---------------------------
        # body: 전부 RSTB (stage0~3)
        # ---------------------------
        self.layers = nn.ModuleList()
        for i in range(len(depths)):
            layer = RSTB(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i],
                num_heads=num_heads[i],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                norm_layer=norm_layer, downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size, patch_size=patch_size,
                resi_connection=resi_connection
            )
            self.layers.append(layer)

        self.norm = norm_layer(embed_dim)

        # after-body conv (동일)
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        else:
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1),
            )

        # detail branch (SiLU) + learnable gate (동일)
        self.detail_enhancement = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim // 2, embed_dim // 2, 3, 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(embed_dim // 2, embed_dim, 1, 1, 0),
        )
        self.detail_gate: Optional[Gate] = Gate(init=detail_scale) if detail_scale > 0 else None

        # upsampler
        if upsampler == 'pixelshuffle':
            self.conv_before_upsample = nn.Sequential(
                nn.Conv2d(embed_dim, num_feat, 3, 1, 1),
                nn.LeakyReLU(inplace=True)
            )
            self.upsample = Upsample(upscale, num_feat)
            self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        self.apply(self._init_weights)

    # init
    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # features
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        for layer in self.layers:
            x = layer(x, x_size)
        x = self.norm(x)
        x = self.patch_unembed(x, x_size)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2:]
        x = self.check_image_size(x)

        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range

        x = self.conv_first(x)
        body = self.forward_features(x)
        body = self.conv_after_body(body) + x

        if self.detail_gate is not None:
            body = body + self.detail_gate(self.detail_enhancement(body))

        x = self.conv_before_upsample(body)
        x = self.conv_last(self.upsample(x))

        x = x / self.img_range + self.mean
        if self.out_clip:
            x = x.clamp(0.0, 1.0)
        return x[:, :, :H * self.upscale, :W * self.upscale]

    def check_image_size(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        return torch.nn.functional.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')


# 대소문자/대체 이름도 등록
ARCH_REGISTRY._do_register('swinir_r4rstb', SwinIRR4RSTB)
ARCH_REGISTRY._do_register('swinirr4rstb', SwinIRR4RSTB)

