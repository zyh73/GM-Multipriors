import functools
import torch
import torch.nn as nn
import torch.nn.functional as F
import models.archs.arch_util as arch_util
import numpy as np
import cv2
from models.archs.CFblock import *
from  models.archs import build_model
import time
from models.archs.PatchMamba import *
from models.archs.RFGM import *

import math
from einops import rearrange, repeat
from mamba_ssm import selective_scan_fn
##########################################################################
class IlluminationExtractor(nn.Module):
    """
    Returns K single-op illumination maps stacked along channel dim.
    Toggle which maps to use via 'use_flags'.
    """
    def __init__(self,
                 use_flags = None,##修改过
                 eps: float = 1e-6):
        super().__init__()
        # default: enable all six
        default = dict(mean=False, rec709=True, vmax=True, lightness=True, ycgco=False, l2norm=True)
        self.use = default# if use_flags is None else {**default, **use_flags}
        self.eps = eps
        # fixed weights for Rec.709
        self.register_buffer("w_rec709", torch.tensor([0.2126, 0.7152, 0.0722]).view(1,3,1,1))
        # fixed weights for YCgCo Y = 1/4 R + 1/2 G + 1/4 B
        self.register_buffer("w_ycgco", torch.tensor([0.25, 0.5, 0.25]).view(1,3,1,1))

        # list order to keep channel order deterministic
        self.order = [k for k, v in self.use.items() if v]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert C == 3, "Input must be RGB (B,3,H,W)"
        maps = []
        R, G, Bc = x[:,0:1], x[:,1:2], x[:,2:3]

        if self.use.get("mean", False):
            maps.append((R + G + Bc) / 3.0)
        if self.use.get("rec709", False):
            maps.append((x * self.w_rec709).sum(dim=1, keepdim=True))
        if self.use.get("vmax", False):
            maps.append(torch.maximum(R, torch.maximum(G, Bc)))
        if self.use.get("lightness", False):
            mx = torch.maximum(R, torch.maximum(G, Bc))
            mn = torch.minimum(R, torch.minimum(G, Bc))
            maps.append((mx + mn) / 2.0)
        if self.use.get("ycgco", False):
            maps.append((x * self.w_ycgco).sum(dim=1, keepdim=True))
        if self.use.get("l2norm", False):
            maps.append(torch.sqrt(R*R + G*G + Bc*Bc + self.eps))

        return torch.cat(maps, dim=1)  # (B, K, H, W)
    


class ChrominanceExtractor(nn.Module):
    """
    Returns K_C chrominance maps stacked along channel dim.
    Toggle which maps to use via 'use_flags'.
    All maps are formula-based & fast.
    """
    def __init__(self, use_flags = None, eps: float = 1e-6):
        super().__init__()
        default = dict(
            yuv_uv=False,       # U, V (BT.601)
            ycbcr_cbcr=True,   # Cb, Cr (BT.601)
            opponent=False,     # O1, O2
            chroma_rg=True,    # r, g (chromaticity)
            hsv_s=True         # saturation S
        )
        self.use = default# if use_flags is None else {**default, **use_flags}
        self.eps = eps

        # Fixed matrices (BT.601)
        # YUV (Y = 0.299R + 0.587G + 0.114B), we only use U,V
        self.register_buffer("yuv_U", torch.tensor([-0.14713, -0.28886, 0.436]).view(1,3,1,1))
        self.register_buffer("yuv_V", torch.tensor([ 0.61500, -0.51499, -0.10001]).view(1,3,1,1))

        # YCbCr luma coeffs for Y (reuse from Illum if needed); for Cb, Cr we can use direct linear forms:
        self.register_buffer("ycbcr_Cb", torch.tensor([-0.168736, -0.331264, 0.5]).view(1,3,1,1))
        self.register_buffer("ycbcr_Cr", torch.tensor([ 0.5,      -0.418688, -0.081312]).view(1,3,1,1))

        # Opponent color space
        self.register_buffer("opp_O1", torch.tensor([ 1.0, -1.0,  0.0]).view(1,3,1,1) / (2**0.5))
        self.register_buffer("opp_O2", torch.tensor([ 1.0,  1.0, -2.0]).view(1,3,1,1) / (6**0.5))

        # Keep deterministic channel order
        self.order = []
        if self.use.get('yuv_uv', False):
            self.order += ['U','V']
        if self.use.get('ycbcr_cbcr', False):
            self.order += ['Cb','Cr']
        if self.use.get('opponent', False):
            self.order += ['O1','O2']
        if self.use.get('chroma_rg', False):
            self.order += ['r','g']
        if self.use.get('hsv_s', False):
            self.order += ['S']

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert C == 3, "Input must be RGB (B,3,H,W)"
        R, G, Bc = x[:,0:1], x[:,1:2], x[:,2:3]
        maps = []

        # YUV U,V (no Y)
        if self.use.get('yuv_uv', False):
            maps.append((x * self.yuv_U).sum(1, keepdim=True))  # U
            maps.append((x * self.yuv_V).sum(1, keepdim=True))  # V

        # YCbCr Cb, Cr (linear forms)
        if self.use.get('ycbcr_cbcr', False):
            maps.append((x * self.ycbcr_Cb).sum(1, keepdim=True))  # Cb
            maps.append((x * self.ycbcr_Cr).sum(1, keepdim=True))  # Cr

        # Opponent O1,O2
        if self.use.get('opponent', False):
            maps.append((x * self.opp_O1).sum(1, keepdim=True))    # O1
            maps.append((x * self.opp_O2).sum(1, keepdim=True))    # O2

        # Chromaticity r,g
        if self.use.get('chroma_rg', False):
            denom = (R + G + Bc).clamp_min(self.eps)
            maps.append(R / denom)  # r
            maps.append(G / denom)  # g

        # HSV Saturation S = 1 - min/max
        if self.use.get('hsv_s', False):
            mx = torch.maximum(R, torch.maximum(G, Bc))
            mn = torch.minimum(R, torch.minimum(G, Bc))
            S = (mx - mn) / (mx.clamp_min(self.eps))  # 1 - mn/mx
            maps.append(S)

        return torch.cat(maps, dim=1) if maps else torch.zeros(B,0,H,W, device=x.device, dtype=x.dtype)
#################################################################################

class low_light_mamba(nn.Module):
    def __init__(self, nf=64, nframes=5, groups=8, front_RBs=5, back_RBs=10, center=None,
                 predeblur=False, HR_in=False, w_TSA=True):
        super(low_light_mamba, self).__init__()
        self.nf = nf
        self.center = nframes // 2 if center is None else center
        self.is_predeblur = True if predeblur else False
        self.HR_in = True if HR_in else False
        self.w_TSA = w_TSA
        ResidualBlock_noBN_f = functools.partial(arch_util.ResidualBlock_noBN, nf=nf)
        

        if self.HR_in:
            self.conv_first_01 = nn.Conv2d(3, nf, 3, 1, 1, bias=True)
            self.conv_first_2 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)##
            self.conv_first_3 = nn.Conv2d(nf, nf, 3, 2, 1, bias=True)##
        else:
            self.conv_first = nn.Conv2d(3, nf, 3, 1, 1, bias=True)

        self.feature_extraction = arch_util.make_layer(ResidualBlock_noBN_f, front_RBs)
        
        self.recon_trunk = arch_util.make_layer(ResidualBlock_noBN_f, back_RBs)
        

        self.upconv1 = nn.Conv2d(nf*2, nf * 4, 3, 1, 1, bias=True)
        self.upconv2 = nn.Conv2d(nf*2, nf * 4, 3, 1, 1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(2)
        self.HRconv = nn.Conv2d(64*2, 64, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=False)
        self.recon_trunk_light = arch_util.make_layer(ResidualBlock_noBN_f, 6)
        
        self.vmamba = build_model()
        self.select_gate = Generate_gate()
        self.select_gate2 = Generate_gate(channels=nf)
        self.select_gate3 =  Generate_gate(channels=nf)
        self.fusegrad2 = nn.Conv2d(nf+12, nf, 3, 1, 1, bias=True)
        self.conv_nf = nn.Conv2d(3, nf, 3, 1, 1, bias=True)


        # 编码器阶段（64 通道）
        self.GMambaBlock_enc1 = lowlight_GMamba(dim=64)
        self.GMambaBlock_enc2 = lowlight_GMamba(dim=64)
        self.GMambaBlock_enc3 = lowlight_GMamba(dim=64)

        # 解码器阶段
        self.GMambaBlock_dec1 = lowlight_GMamba(dim=64)  # upconv1 输出
        self.GMambaBlock_dec2 = lowlight_GMamba(dim=64)  # upconv2 输出
        self.GMambaBlock_dec3 = lowlight_GMamba(dim=64)   # HRconv 输出
        
        #瓶颈层
        #self.bottleneck = GMambaBlock(dim=64)


        #注入先验知识
        illum_flags = None,
        chroma_flags = None,
        self.illum_extractor = IlluminationExtractor(illum_flags)
        self.chroma_extractor = ChrominanceExtractor(chroma_flags)

        #self.illum_stem  = nn.Conv2d(max(1,6), 64, 1, 1, 0, bias=True)
        # 使用 stride=2 的 3x3 卷积，同时改变通道数和下采样
        #self.chroma_stem = nn.Conv2d(max(1, 9), 12, kernel_size=3, stride=2, padding=1, bias=True)
        #self.chroma_stem = nn.Conv2d(max(1,9), 12, 1, 1, 0, bias=True)
        self.FT1 = nn.Conv2d(64+4, 64, 3, 1, 1, bias=True)
        self.FT2 = nn.Conv2d(64+10, 64, 3, 1, 1, bias=True)
        self.C2 = nn.Conv2d(5, 10, 3, 2, 1, bias=True)
        
        self.ProcessBlock1 = ProcessBlock1()
        self.ProcessBlock2 = ProcessBlock2()






    def forward(self, x,nf,nfg):
        x_center = x
        center = nf[:,:,1:-1,1:-1]
        left = nf[:,:,0:-2,1:-1]
        right = nf[:, :, 2:, 1:-1]
        top = nf[:, :, 1:-1, 0:-2]
        bottom = nf[:, :, 1:-1, 2:]
        ##***************************************************************************
        L_stack = self.illum_extractor(x)


        C_stack = self.chroma_extractor(x)

        


     

        #fL = self.illum_stem(L_stack)

        #fC = self.chroma_stem(C_stack)
 
        
        




        ##以上为数据预处理部分
        
        nfea= self.conv_nf(nf)##先验1
        #nfea= fL##先验1
        
        
        L1_fea_1 = self.lrelu(self.conv_first_01(x_center))
        L1_fea_1_y = L1_fea_1
        L1_fea_1 = self.GMambaBlock_enc1(L1_fea_1)##
        
        L1_fea_2 = self.lrelu(self.conv_first_2(L1_fea_1))
        L1_fea_2_y = L1_fea_2   
        L1_fea_2 = self.GMambaBlock_enc2(L1_fea_2)##
        
        L1_fea_3 = self.lrelu(self.conv_first_3(L1_fea_2))
        L1_fea_3 = self.GMambaBlock_enc3(L1_fea_3)##
        

        fL = torch.concat([L1_fea_1,L_stack], dim=1)##先验1融合
        fL = self.FT1(fL)##先验1特征传递
        fL = self.ProcessBlock1(L1_fea_1_y,fL)##先验1特征提取


        gate= self.select_gate(L1_fea_1)



        ##L1_fea_1 = gate*nfea + (1-gate)*L1_fea_1 被取代了
        L1_fea_1 = gate*fL + (1-gate)*L1_fea_1##加权相加

        height = L1_fea_2.shape[2]
        width = L1_fea_2.shape[3]
        top_g = F.interpolate(center - top, size=(height, width))
        bottom_g = F.interpolate(center - bottom, size=(height, width))
        left_g = F.interpolate(center - left, size=(height, width))
        right_g = F.interpolate(center - right, size=(height, width))
        L2_fea_grad = torch.cat([top_g , bottom_g , left_g , right_g],dim=1)##先验2
        #L2_fea_grad = fC##先验2
        

        ##nfL1_fea_2 = self.fusegrad2(torch.cat([L1_fea_2,L2_fea_grad], dim=1)) 被取代了

        cL = torch.concat([L1_fea_2,self.C2(C_stack)], dim=1)##先验2融合
        cL = self.FT2(cL)##先验2特征传递
        cL = self.ProcessBlock2(L1_fea_2_y,cL)##先验2特征提取
        gate2= self.select_gate2(L1_fea_2)

        ##gate2 = self.select_gate2(nfL1_fea_2)

  

        L1_fea_2 = gate2*cL + (1-gate2)*L1_fea_2
        height = L1_fea_3.shape[2]
        width = L1_fea_3.shape[3]
        nfg = F.interpolate(nfg, size=(height, width))##先验3
        nfgavg = (nfg[:,0:1,:,:]+ nfg[:,1:2,:,:]+nfg[:,2:3,:,:])/3

 

        fea = self.feature_extraction(L1_fea_3)
        #nffea = L1_fea_3 + nfgavg 
        #gate3 = self.select_gate3(nffea)
        #fea = gate3 * nffea + (1 - gate3) * fea
        fea_light = self.recon_trunk_light(fea)
        fea_long=self.vmamba(fea)
        fea = fea_long+fea_light
        out_noise = self.recon_trunk(fea)

        #试验
        #print("xaxa*****************************************")
        #x_core = self.AmpNet(x)#

        #out_noise_1 = self.encoder_decoder(x_core, x_center)#



        
        out_noise = torch.cat([out_noise, L1_fea_3], dim=1)
        out_noise = self.lrelu(self.pixel_shuffle(self.upconv1(out_noise)))
        ##out_noise = self.lrelu(self.pixel_shuffle(out_noise))##
        out_noise = self.GMambaBlock_dec1(out_noise)##


        h = min(out_noise.shape[2], L1_fea_2.shape[2])
        w = min(out_noise.shape[3], L1_fea_2.shape[3])

        out_noise = out_noise[:, :, :h, :w]
        L1_fea_2 = L1_fea_2[:, :, :h, :w]




        out_noise = torch.cat([out_noise, L1_fea_2], dim=1)
        out_noise = self.lrelu(self.pixel_shuffle(self.upconv2(out_noise)))
        ##out_noise = self.lrelu(self.pixel_shuffle(out_noise))##
        out_noise = self.GMambaBlock_dec2(out_noise)##


        h = min(out_noise.shape[2], L1_fea_1.shape[2])
        w = min(out_noise.shape[3], L1_fea_1.shape[3])

        out_noise = out_noise[:, :, :h, :w]
        L1_fea_1 = L1_fea_1[:, :, :h, :w]

        #out_noise = torch.cat([out_noise, L1_fea_1], dim=1)



        out_noise = torch.cat([out_noise, L1_fea_1], dim=1)
        out_noise = self.lrelu(self.HRconv(out_noise))
        out_noise = self.GMambaBlock_dec3(out_noise)##
        


        out_noise = self.conv_last(out_noise)
        out_noise = out_noise + x_center
        return out_noise

########################################################
class DropPath(nn.Module):
    """Stochastic Depth (drop_path)"""
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x / keep_prob * random_tensor


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

########################################################

class lowlight_g(nn.Module):

    def __init__(self, d_model, reduction=4):
        super().__init__()
        self.d_model = d_model

        self.freq_conv = nn.Sequential(
            nn.Conv2d(d_model, d_model // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // reduction, d_model, 1),
            nn.Sigmoid()
        )

        self.adaptive_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(d_model, d_model // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // reduction, 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, spatial_feat, freq_feat):

        freq_enhanced = freq_feat * self.freq_conv(freq_feat)

        combined_feat = spatial_feat + freq_enhanced
        weights = self.adaptive_weight(combined_feat)
        spatial_weight = weights[:, 0:1, :, :]
        freq_weight = weights[:, 1:2, :, :]
        output = spatial_weight * spatial_feat + freq_weight * freq_enhanced

        return output, freq_weight.squeeze()


class lowlight_e(nn.Module):

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

        self.low_freq_weight = nn.Parameter(torch.ones(1))
        self.high_freq_weight = nn.Parameter(torch.ones(1))

        self.low_freq_proj = nn.Linear(d_model, d_model)
        self.high_freq_proj = nn.Linear(d_model, d_model)

        self.freq_fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model)
        )


        self.weight_norm = nn.Sigmoid()

    def forward(self, x, H, W):
        B, L, D = x.shape


        x_img = rearrange(x, 'b (h w) d -> b d h w', h=H, w=W)


        x_freq = torch.fft.rfft2(x_img, dim=(-2, -1))
        x_freq_mag = torch.abs(x_freq)


        spatial_feat = rearrange(x_img, 'b d h w -> b (h w) d')


        low_weight = self.weight_norm(self.low_freq_weight)
        high_weight = self.weight_norm(self.high_freq_weight)

        freq_h, freq_w = x_freq.shape[-2], x_freq.shape[-1]
        low_freq_mask = torch.zeros_like(x_freq_mag)
        center_h, center_w = freq_h // 4, freq_w // 4
        low_freq_mask[:, :, :center_h, :center_w] = 1

        low_freq = x_freq * low_freq_mask
        low_freq_spatial = torch.fft.irfft2(low_freq, s=(H, W), dim=(-2, -1))
        low_freq_feat = self.low_freq_proj(rearrange(low_freq_spatial, 'b d h w -> b (h w) d'))
        low_freq_feat = low_freq_feat * low_weight

        high_freq_mask = torch.ones_like(x_freq_mag)
        high_freq_mask[:, :, :center_h, :center_w] = 0

        high_freq = x_freq * high_freq_mask
        high_freq_spatial = torch.fft.irfft2(high_freq, s=(H, W), dim=(-2, -1))
        high_freq_feat = self.high_freq_proj(rearrange(high_freq_spatial, 'b d h w -> b (h w) d'))
        high_freq_feat = high_freq_feat * high_weight

        combined_freq = torch.cat([spatial_feat, low_freq_feat, high_freq_feat], dim=-1)
        freq_enhanced = self.freq_fusion(combined_freq)


        return freq_enhanced, x_freq_mag, freq_weights


class lowlight_Mixer(nn.Module):

    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=4,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            conv_bias=True,
            bias=False,
            use_fast_path=True,
            layer_idx=None,
            device=None,
            dtype=None,
            use_frequency=True,
            safe_mode=False,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        self.use_frequency = use_frequency
        self.safe_mode = safe_mode

        # SSM组件
        self.in_proj = nn.Linear(self.d_model, self.d_inner, bias=bias, **factory_kwargs)
        self.x_proj = nn.Linear(
            self.d_inner // 2, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner // 2, bias=True, **factory_kwargs)

        # 初始化dt参数
        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(self.d_inner // 2, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True

        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner // 2,
        ).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner // 2, device=device))
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

        self.conv1d_x = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )
        self.conv1d_z = nn.Conv1d(
            in_channels=self.d_inner // 2,
            out_channels=self.d_inner // 2,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner // 2,
            **factory_kwargs,
        )

        if self.use_frequency:
            try:

                self.freq_ratio = nn.Parameter(torch.tensor(0.5))
                self.freq_ratio_norm = nn.Sigmoid()

                self.freq_ssm = lowlight_e(d_model=self.d_inner // 2)
                self.freq_adaptive = lowlight_g(self.d_inner // 2)
                self.freq_gate = nn.Sequential(
                    nn.Linear(self.d_inner // 2, self.d_inner // 4),
                    nn.ReLU(),
                    nn.Linear(self.d_inner // 4, 1),
                    nn.Sigmoid()
                )
            except Exception as e:
                self.use_frequency = False

    def forward(self, hidden_states, H=None, W=None):
        original_shape = hidden_states.shape

        if hidden_states.dim() == 4:
            B, H, W, D = hidden_states.shape
            hidden_states = rearrange(hidden_states, 'b h w d -> b (h w) d')
        elif hidden_states.dim() == 3:
            if len(original_shape) == 3:
                B, L, D = hidden_states.shape

                if H is not None and W is not None:
                    if L == H * W:

                        pass
                    else:
                        if L == H * W:
                            pass
                        else:
                            raise ValueError(f"L={L} doesn't match H*W={H * W}. "
                                             f"Please check if H, W are window sizes for windowed input.")
                else:
                    H = W = int(math.sqrt(L))
                    if H * W != L:
                        raise ValueError(f"Cannot infer square H, W from L={L}. "
                                         f"Please provide H, W explicitly.")
            else:
                raise ValueError(f"Unexpected input shape: {original_shape}")
        else:
            raise ValueError(f"Input should be 3D (B, L, D) or 4D (B, H, W, D), got {hidden_states.dim()}D")

        seqlen = H * W

        current_B, current_L, current_D = hidden_states.shape
        if current_L != seqlen:
            raise ValueError(f"Sequence length {current_L} doesn't match H*W={seqlen}. "
                             f"Input shape: {original_shape}, H={H}, W={W}")
        B = current_B

        A = -torch.exp(self.A_log.float())

        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)

        x = rearrange(x, "b l d -> b d l")
        z = rearrange(z, "b l d -> b d l")

        try:
            x = F.silu(F.conv1d(input=x, weight=self.conv1d_x.weight, bias=self.conv1d_x.bias,
                                padding='same', groups=self.d_inner // 2))
            z = F.silu(F.conv1d(input=z, weight=self.conv1d_z.weight, bias=self.conv1d_z.bias,
                                padding='same', groups=self.d_inner // 2))

            if hasattr(self, '_debug_mode') and self._debug_mode:
                print(f"🔍 Debug: After conv1d - x.shape={x.shape}, z.shape={z.shape}")

        except Exception as e:
            print(f"❌ Error in convolution: {e}")
            print(f"   x.shape: {x.shape}, z.shape: {z.shape}")
            print(f"   conv1d_x.weight.shape: {self.conv1d_x.weight.shape}")
            print(f"   d_inner: {self.d_inner}, groups: {self.d_inner // 2}")
            raise e

        freq_weights_info = {}
        if self.use_frequency and hasattr(self, 'freq_ssm'):
            try:
                x_seq = rearrange(x, "b d l -> b l d")
                freq_enhanced_x, freq_mag, freq_weights = self.freq_ssm(x_seq, H, W)
                freq_enhanced_x = rearrange(freq_enhanced_x, "b l d -> b d l")

                adaptive_freq_ratio = self.freq_ratio_norm(self.freq_ratio)

                freq_importance = self.freq_gate(rearrange(freq_enhanced_x, "b d l -> b l d")).mean(dim=1)  # (B, 1)

                if x.shape[-1] != H * W or freq_enhanced_x.shape[-1] != H * W:
                    if hasattr(self, '_debug_mode') and self._debug_mode:
                        print(f"⚠️ Warning: Shape mismatch in frequency processing")
                        print(f"  x.shape={x.shape}, freq_enhanced_x.shape={freq_enhanced_x.shape}")
                        print(
                            f"  Expected L=H*W={H * W}, but got x.L={x.shape[-1]}, freq.L={freq_enhanced_x.shape[-1]}")
                    freq_weights_info = {'status': 'shape_mismatch_skipped'}

                else:
                    x_spatial = rearrange(x, "b d l -> b d h w", h=H, w=W)
                    x_freq = rearrange(freq_enhanced_x, "b d l -> b d h w", h=H, w=W)

                    x_fused, freq_adaptive_weight = self.freq_adaptive(x_spatial, x_freq)
                    x = rearrange(x_fused, "b d h w -> b d l")


                    freq_gate_weight = freq_importance.unsqueeze(-1).unsqueeze(-1)  # (B, 1, 1)
                    final_freq_weight = adaptive_freq_ratio * freq_gate_weight
                    x = x * (1 + final_freq_weight)

                    freq_weights_info = {
                        'status': 'success',
                        'adaptive_freq_ratio': adaptive_freq_ratio.item(),
                        'low_freq_weight': freq_weights['low_freq_weight'],
                        'high_freq_weight': freq_weights['high_freq_weight'],
                        'avg_freq_importance': freq_importance.mean().item(),
                        'avg_adaptive_weight': freq_adaptive_weight.mean().item()
                    }

            except Exception as e:
                if hasattr(self, '_debug_mode') and self._debug_mode:
                    print(f"⚠️ Warning: Error in frequency processing: {e}")
                    print(f"  Skipping frequency enhancement for this layer")
                freq_weights_info = {'status': 'error', 'error_msg': str(e)}

        try:
            x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
            dt, B_ssm, C_ssm = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=seqlen)
            B_ssm = rearrange(B_ssm, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
            C_ssm = rearrange(C_ssm, "(b l) dstate -> b dstate l", l=seqlen).contiguous()

            if hasattr(self, '_debug_mode') and self._debug_mode:
                print(f"🔍 Debug: SSM params - dt.shape={dt.shape}, B.shape={B_ssm.shape}, C.shape={C_ssm.shape}")

            # 选择性扫描
            y = selective_scan_fn(x,
                                  dt,
                                  A,
                                  B_ssm,
                                  C_ssm,
                                  self.D.float(),
                                  z=None,
                                  delta_bias=self.dt_proj.bias.float(),
                                  delta_softplus=True,
                                  return_last_state=None)

        except Exception as e:
            print(f"❌ Error in SSM processing: {e}")
            print(f"   x.shape: {x.shape}")
            print(f"   seqlen: {seqlen}")
            raise e

        try:
            y = torch.cat([y, z], dim=1)
            y = rearrange(y, "b d l -> b l d")
            out = self.out_proj(y)

            if hasattr(self, '_debug_mode') and self._debug_mode:
                print(f"🔍 Debug: Final output shape = {out.shape}")

        except Exception as e:
            print(f"❌ Error in final output processing: {e}")
            print(f"   y.shape: {y.shape}, z.shape: {z.shape}")
            raise e

        if hasattr(self, '_return_weights') and self._return_weights:
            return out, freq_weights_info
        return out



def window_partition(x, window_size):
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    windows = x.permute(0, 2, 4, 3, 5, 1).reshape(-1, window_size * window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.reshape(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 5, 1, 3, 2, 4).reshape(B, windows.shape[2], H, W)
    return x


class lowlight_GMamba(nn.Module):
    def __init__(self,
                 dim=128,
                 
                 drop=0.,
                 drop_path=0.,
                 act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm,
                 
                 layer_scale=None,
                 window_size=7,###########################窗口大小
                 ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.window_size = window_size

        self.lowlight_mixer = lowlight_Mixer(d_model=dim,
                                        d_state=8,
                                        d_conv=3,
                                        expand=1,
                                        use_frequency=True,
                                        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        
        
        use_layer_scale = layer_scale is not None and type(layer_scale) in [int, float]
        self.gamma_1 = nn.Parameter(layer_scale * torch.ones(dim)) if use_layer_scale else 1
        self.gamma_2 = nn.Parameter(layer_scale * torch.ones(dim)) if use_layer_scale else 1

    def forward(self, x):
        B, C, H, W = x.shape
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        if pad_r > 0 or pad_b > 0:
            x = torch.nn.functional.pad(x, (0, pad_r, 0, pad_b))
            _, _, Hp, Wp = x.shape
        else:
            Hp, Wp = H, W

        x_windowed = window_partition(x, self.window_size)  # (num_windows*B, window_size*window_size, C)
        x_windowed = x_windowed + self.drop_path(self.gamma_1 * self.lowlight_mixer(self.norm1(x_windowed)))
        

        x = window_reverse(x_windowed, self.window_size, Hp, Wp)

        if pad_r > 0 or pad_b > 0:
            x = x[:, :, :H, :W].contiguous()

        return x


class fea_exa1(nn.Module):
    def __init__(self,channels):
        super(fea_exa1, self).__init__()
        self.expand_conv = nn.Conv2d(1, channels, kernel_size=1, stride=1, padding=0)
        self.conv0 = nn.Conv2d(64, 64, 1, 1, 0)
        self.conv1 = nn.Conv2d(64, 64, 1, 1, 0)
        self.process1_pha = nn.Sequential(
            nn.Conv2d(64, 64, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 64, 1, 1, 0)
        )

    def forward(self, mag0, mag1):
        B, C, H, W = mag0.shape

        mag0 = torch.fft.rfft2(mag0, norm='backward')
        mag1 = torch.fft.rfft2(mag1, norm='backward')
        mag0_freq = torch.abs(mag0)
        mag1_freq = torch.abs(mag1)
        mag_y = mag1_freq   
        mag0_freq = self.conv0(mag0_freq)
        mag1_freq = self.conv1(mag1_freq)
        pha1 = torch.angle(mag1)
        pha1 = self.process1_pha(pha1)



        

        # 展平为 (B, C, H*W)
        mag0_flat = mag0_freq.view(B, C, -1)
        mag1_flat = mag1_freq.view(B, C, -1)

        # L2归一化
        mag0_norm = F.normalize(mag0_flat, dim=-1)  # (B, C, H*W)
        mag1_norm = F.normalize(mag1_flat, dim=-1)  # (B, C, H*W)

        # 计算相似度矩阵 (B, C, C)
        similarity_matrix = torch.bmm(mag0_norm, mag1_norm.transpose(1, 2))
        
        # 每个通道的相似度得分：对C个维度取平均 (B, C)
        similarity_scores = similarity_matrix.mean(dim=-1)

        # ========== 改动开始 ==========
        # 获取最大相似度对应的索引 
        top1_indices = torch.argmax(similarity_scores,dim=-1)  
        mag0_top1 = torch.stack([mag_y[b, top1_indices[b]] for b in range(B)], dim=0).unsqueeze(1)  # (B, 1, H, W)
        mag0_expanded = self.expand_conv(mag0_top1)  # (B, C, H, W)
        mag0_weight = torch.sigmoid(mag0_expanded)  # (B, C, H, W)
        fused_features = mag0_weight * mag_y + mag_y  # (B, C, H, W) ##加性引导
        real = fused_features * torch.cos(pha1)
        imag = fused_features * torch.sin(pha1)
        x_out_freq = torch.complex(real, imag)
        x_out = torch.fft.irfft2(x_out_freq, s=(H, W), norm='backward')



        return x_out


class fea_exa2(nn.Module):
    def __init__(self,channels):
        super(fea_exa2, self).__init__()
        self.expand_conv = nn.Conv2d(1, channels, kernel_size=1, stride=1, padding=0)
        self.conv0 = nn.Conv2d(64, 64, 1, 1, 0)
        self.conv1 = nn.Conv2d(64, 64, 1, 1, 0)
        self.process1_pha = nn.Sequential(
            nn.Conv2d(64, 64, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 64, 1, 1, 0)
        )

    def forward(self, mag0, mag1):
        B, C, H, W = mag0.shape
        mag_y = mag1

        mag0 = torch.fft.rfft2(mag0, norm='backward')
        mag1 = torch.fft.rfft2(mag1, norm='backward')
        mag0_freq = torch.abs(mag0)
        mag1_freq = torch.abs(mag1)
        mag_y = mag1_freq
        mag0_freq = self.conv0(mag0_freq)
        mag1_freq = self.conv1(mag1_freq)
        pha1 = torch.angle(mag1)
        pha1 = self.process1_pha(pha1)



        

        # 展平为 (B, C, H*W)
        mag0_flat = mag0_freq.view(B, C, -1)
        mag1_flat = mag1_freq.view(B, C, -1)

        # L2归一化
        mag0_norm = F.normalize(mag0_flat, dim=-1)  # (B, C, H*W)
        mag1_norm = F.normalize(mag1_flat, dim=-1)  # (B, C, H*W)

        # 计算相似度矩阵 (B, C, C)
        similarity_matrix = torch.bmm(mag0_norm, mag1_norm.transpose(1, 2))
        
        # 每个通道的相似度得分：对C个维度取平均 (B, C)
        similarity_scores = similarity_matrix.mean(dim=-1)

        # ========== 改动开始 ==========
        # 获取最大相似度对应的索引 
        top1_indices = torch.argmax(similarity_scores,dim=-1)  
        mag0_top1 = torch.stack([mag_y[b, top1_indices[b]] for b in range(B)], dim=0).unsqueeze(1)  # (B, 1, H, W)
        mag0_expanded = self.expand_conv(mag0_top1)  # (B, C, H, W)
        mag0_weight = torch.sigmoid(mag0_expanded)  # (B, C, H, W)
        fused_features = mag0_weight * mag_y + mag_y  # (B, C, H, W) 
        real = fused_features * torch.cos(pha1)
        imag = fused_features * torch.sin(pha1)
        x_out_freq = torch.complex(real, imag)
        x_out = torch.fft.irfft2(x_out_freq, s=(H, W), norm='backward')



        return x_out


class ProcessBlock2(nn.Module):
    def __init__(self):
        super(ProcessBlock2,self).__init__()
        self.fea_exa20 = fea_exa2(64)
        #self.fea_exa21 = fea_exa2(64)
        #self.fea_exa22 = fea_exa2(64)
        #self.fea_exa23 = fea_exa2(64)


    def forward(self, mag0, mag1):
        
        x = mag1
        x1 = self.fea_exa20(mag0, x)
        #x2 = self.fea_exa21(mag0, x1)
        #x3 = self.fea_exa22(mag0, x2)
        #x4 = self.fea_exa23(mag0, x3)



        return x1


class ProcessBlock1(nn.Module):
    def __init__(self):
        super(ProcessBlock1,self).__init__()
        self.fea_exa10 = fea_exa1(64)
        #self.fea_exa11 = fea_exa1(64)
        #self.fea_exa12 = fea_exa1(64)
        #self.fea_exa13 = fea_exa1(64)


    def forward(self, mag0, mag1):
        
        x = mag1
        x1 = self.fea_exa10(mag0, x)
        #x2 = self.fea_exa11(mag0, x1)
        #x3 = self.fea_exa12(mag0, x2)
        #x4 = self.fea_exa13(mag0, x3)



        return x1


