import torch
import torch.nn.functional as F
from utils import *
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import math
from Mamba import LKMamba
import numpy as np
import os


__all__ = ['FreLKM_Unet'] 


class DWConv(nn.Module):
    def __init__(self, dim_i, dim_o, kernel_size, stride = 1, padding = 1):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim_i, dim_i, kernel_size, stride, padding, bias=True, groups=dim_i)
        self.point_conv = nn.Conv2d(dim_i, dim_o, kernel_size, stride, padding,bias=True, groups=1)

    def forward(self, x):
        x = self.dwconv(x)
        x = self.point_conv(x)
        return x


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            DWConv(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            DWConv(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)


class D_DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(D_DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            DWConv(in_ch, in_ch, 3, padding=1),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            DWConv(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)


class FreLKM_Unet(nn.Module):
    def __init__(self, num_classes, input_channels=3, deep_supervision=False, embed_dims=[16, 32, 64, 128, 256]):
        super().__init__()

        self.deep_supervision = deep_supervision

        self.conv1 = DoubleConv(input_channels, embed_dims[0])
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = DoubleConv(embed_dims[0], embed_dims[1])
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = DoubleConv(embed_dims[1], embed_dims[2])
        self.pool3 = nn.MaxPool2d(2)
        self.pool4 = nn.MaxPool2d(2)
        self.conv4 = nn.Sequential(
            nn.Conv2d(embed_dims[2], embed_dims[3]),
            nn.BatchNorm2d(embed_dims[3]),
            nn.ReLU(inplace=True)
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(embed_dims[3], embed_dims[4]),
            nn.BatchNorm2d(embed_dims[4]),
            nn.ReLU(inplace=True)
        )
        self.conv6 = nn.Sequential(
            nn.Conv2d(embed_dims[4], embed_dims[3]),
            nn.BatchNorm2d(embed_dims[3]),
            nn.ReLU(inplace=True)
        )
        self.conv7 = nn.Sequential(
            nn.Conv2d(embed_dims[3], embed_dims[2]),
            nn.BatchNorm2d(embed_dims[2]),
            nn.ReLU(inplace=True)
        )
        self.LKM1 = LKMamba(32, 4, rms_norm=True, residual_in_fp32=True, fused_add_norm=True) #embed_dims[3] 32
        self.LKM2 = LKMamba(128, 4, rms_norm=True, residual_in_fp32=True, fused_add_norm=True) #embed_dims[4] 128
        self.LKM3 = LKMamba(32, 4, rms_norm=True, residual_in_fp32=True, fused_add_norm=True) #embed_dims[3] 32
        self.local_conv4 = nn.Sequential(
            DWConv(96, 96, 3, stride=1, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True)
        )
        self.local_conv5 = nn.Sequential(
            DWConv(128, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.local_conv6 = nn.Sequential(
            DWConv(96, 96, 3, stride=1, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True)
        )
        self.pool44 = nn.MaxPool2d(2)
        self.pool55 = nn.MaxPool2d(2)
        self.pool66 = nn.MaxPool2d(2)
        self.decoder3 = D_DoubleConv(embed_dims[2], embed_dims[1])
        self.decoder2 = D_DoubleConv(embed_dims[1], embed_dims[0])
        self.decoder1 = D_DoubleConv(embed_dims[0], 8)

        self.cam = CAMGenerator()

        if self.deep_supervision:
            self.final1 = nn.Conv2d(embed_dims[3], num_classes, kernel_size=1)
            self.final2 = nn.Conv2d(embed_dims[2], num_classes, kernel_size=1)
            self.final3 = nn.Conv2d(embed_dims[1], num_classes, kernel_size=1)
            self.final4 = nn.Conv2d(embed_dims[0], num_classes, kernel_size=1)
            self.final5 = nn.Conv2d(8, num_classes, kernel_size=1)
        else:
            self.final = nn.Conv2d(8, num_classes, kernel_size=1)

    def forward(self, x):
        B = x.shape[0]

        ### Conv Stage
        out = self.conv1(x)
        t1 = out #64,16,256,256
        out = self.pool1(out)
        out = self.conv2(out)
        t2 = out #64,32,128,128
        out = self.pool2(out)
        out = self.conv3(out)
        t3 = out #64,64,64,64
        out = self.pool3(out)
        out = self.conv4(out)
        # #Fre-LKM4
        x_low, x_high = torch.split(out, (32, 96), dim=1)
        x_high = self.local_conv4(x_high)
        x0 = x_low
        x_low = self.pool44(x_low)
        res = x0 - F.interpolate(x_low, scale_factor=(2, 2), mode='nearest')
        x_low = self.LKM1(x_low)  # [64,256,16,16]
        x_low = F.interpolate(x_low, scale_factor=(2, 2), mode='bilinear') + res
        out = torch.cat((x_low, x_high), dim=1)
        #------------------------------------------
        out = self.pool4(out)
        out = self.conv5(out)
        #Fre-LKM Bottton
        x_low, x_high = torch.split(out, (128, 128), dim=1)
        x_high = self.local_conv5(x_high)
        x0 = x_low
        x_low = self.pool55(x_low)
        res = x0 - F.interpolate(x_low, scale_factor=(2, 2), mode='nearest')
        x_low = self.LKM2(x_low)  # [64,256,16,16]
        x_low = F.interpolate(x_low, scale_factor=(2, 2), mode='bilinear') + res
        out = torch.cat((x_low, x_high), dim=1)
        #------------------------------------------
        out1 = self.conv6(out) #[64,128,16,16]
        out = F.interpolate(out1, scale_factor=(2, 2), mode='bilinear') #[64,128,32,32]
        #Fre-LKM4
        x_low, x_high = torch.split(out, (32, 96), dim=1)
        x_high = self.local_conv6(x_high)
        x0 = x_low
        x_low = self.pool66(x_low)
        res = x0 - F.interpolate(x_low, scale_factor=(2, 2), mode='nearest')
        x_low = self.LKM3(x_low)  # [64,256,16,16]
        x_low = F.interpolate(x_low, scale_factor=(2, 2), mode='bilinear') + res
        out = torch.cat((x_low, x_high), dim=1)
        #------------------------------------------
        out2 = self.conv7(out) #[64,64,32,32]
        out = F.interpolate(out2, scale_factor=(2, 2), mode='bilinear') #[64,64,64,64]
        ### Conv Stage
        out = torch.add(out, t3) #[64,64,64,64]
        out3 = self.decoder3(out) #[64,32,64,64]
        out = F.interpolate(out3, scale_factor=(2, 2), mode='bilinear') #[64,32,128,128]
        out = torch.add(out, t2) #[64,32,128,128]
        out4 = self.decoder2(out) #[64,16,128,128]
        out = F.interpolate(out4, scale_factor=(2, 2), mode='bilinear') #[64,16,256,256]
        out = torch.add(out, t1) #[64,16,256,256]
        out = self.decoder1(out) #[64,8,256,256]
        if self.deep_supervision:
            output1 = self.final1(out1)
            output2 = self.final2(out2)
            output3 = self.final3(out3)
            output4 = self.final4(out4)
            output5 = self.final5(out)
            return [output1, output2, output3, output4, output5]
        else:
            output = self.final(out)
            return output
