# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import torch
import torch.nn as nn
from timm.layers import DropPath, to_2tuple, trunc_normal_
import torch.nn.functional as F
import os
from loguru import logger

try:
    from torch.hub import load_state_dict_from_url
except ImportError:
    from torch.utils.model_zoo import load_url as load_state_dict_from_url


__all__ = ["ResNet", "resnet18", "resnet34", "resnet50", "resnet101", "resnet152", "resnext50_32x4d", "resnext101_32x8d"]


model_urls = {
    "resnet18": "https://download.pytorch.org/models/resnet18-5c106cde.pth",
    "resnet34": "https://download.pytorch.org/models/resnet34-333f7ec4.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-19c8e357.pth",
    "resnet101": "https://download.pytorch.org/models/resnet101-5d3b4d8f.pth",
    "resnet152": "https://download.pytorch.org/models/resnet152-b121ed2d.pth",
    "resnext50_32x4d": "https://download.pytorch.org/models/resnext50_32x4d-7cdf4587.pth",
    "resnext101_32x8d": "https://download.pytorch.org/models/resnext101_32x8d-8ba56ff5.pth",
}


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1, norm_layer=None):
        super(BasicBlock, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        if groups != 1 or base_width != 64:
            raise ValueError("BasicBlock only supports groups=1 and base_width=64")
        if dilation > 1:
            raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1, base_width=64, dilation=1, norm_layer=None):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):

    def __init__(
        self,
        block,
        layers,
        num_classes=1000,
        zero_init_residual=False,
        groups=1,
        width_per_group=64,
        replace_stride_with_dilation=None,
        norm_layer=None,
    ):
        super(ResNet, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            # each element in the tuple indicates if we should replace
            # the 2x2 stride with a dilated convolution instead
            replace_stride_with_dilation = [False, False, False]
        if len(replace_stride_with_dilation) != 3:
            raise ValueError("replace_stride_with_dilation should be None " "or a 3-element tuple, got {}".format(replace_stride_with_dilation))
        self.groups = groups
        self.base_width = width_per_group
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups, self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups, base_width=self.base_width, dilation=self.dilation, norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.reshape(x.size(0), -1)
        x = self.fc(x)

        return x


def _resnet(arch, block, layers, pretrained_path=None, **kwargs):
    model = ResNet(block, layers, **kwargs)

    if pretrained_path:
        state_dict = torch.load(pretrained_path, map_location="cpu", weights_only=False)

        # 自动适配层结构，忽略不匹配的层
        model_state = model.state_dict()
        new_state_dict = {}
        for k, v in state_dict.items():
            if k in model_state and v.shape == model_state[k].shape:
                new_state_dict[k] = v
            else:
                print(f"Ignored mismatched layer: {k}")
        model_state.update(new_state_dict)
        model.load_state_dict(model_state, strict=False)

    return model


def resnet18(**kwargs):
    """Constructs a ResNet-18 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    pretrained_path = kwargs.pop("pretrained_path", None)
    return _resnet("resnet18", BasicBlock, [2, 2, 2, 2], pretrained_path=pretrained_path, **kwargs)


def resnet34(**kwargs):
    """Constructs a ResNet-34 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    pretrained_path = kwargs.pop("pretrained_path", None)
    return _resnet("resnet34", BasicBlock, [3, 4, 6, 3], pretrained_path=pretrained_path, **kwargs)


def resnet50(**kwargs):
    """Constructs a ResNet-50 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    pretrained_path = kwargs.pop("pretrained_path", None)
    return _resnet("resnet50", Bottleneck, [3, 4, 6, 3], pretrained_path=pretrained_path, **kwargs)


def resnet101(**kwargs):
    """Constructs a ResNet-101 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    pretrained_path = kwargs.pop("pretrained_path", None)
    return _resnet("resnet101", Bottleneck, [3, 4, 23, 3], pretrained_path=pretrained_path, **kwargs)


def resnet152(**kwargs):
    """Constructs a ResNet-152 model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    pretrained_path = kwargs.pop("pretrained_path", None)
    return _resnet("resnet152", Bottleneck, [3, 8, 36, 3], pretrained_path=pretrained_path, **kwargs)


def resnext50_32x4d(**kwargs):
    """Constructs a ResNeXt-50 32x4d model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    pretrained_path = kwargs.pop("pretrained_path", None)
    kwargs["groups"] = 32
    kwargs["width_per_group"] = 4
    return _resnet("resnext50_32x4d", Bottleneck, [3, 4, 6, 3], pretrained_path=pretrained_path, **kwargs)


def resnext101_32x8d(**kwargs):
    """Constructs a ResNeXt-101 32x8d model.
    Args:
        pretrained (bool): If True, returns a model pre-trained on ImageNet
        progress (bool): If True, displays a progress bar of the download to stderr
    """
    pretrained_path = kwargs.pop("pretrained_path", None)
    kwargs["groups"] = 32
    kwargs["width_per_group"] = 8
    return _resnet("resnext101_32x8d", Bottleneck, [3, 4, 23, 3], pretrained_path=pretrained_path, **kwargs)


class ResNet50Encoder(nn.Module):
    def __init__(self, pretrained_path):
        super().__init__()
        resnet = resnet50(pretrained_path="./checkpoints/resnet50-19c8e357.pth")

        # 提取四个阶段的输出（Stage1~Stage4）
        self.stage1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.stage2 = resnet.layer1  # 输出256通道
        self.stage3 = resnet.layer2  # 输出512通道
        self.stage4 = resnet.layer3  # 输出1024通道
        self.stage5 = resnet.layer4  # 输出2048通道

    def forward(self, x):
        s1 = self.stage1(x)  # [B,64,56,56]
        s2 = self.stage2(s1)  # [B,256,56,56]
        s3 = self.stage3(s2)  # [B,512,28,28]
        s4 = self.stage4(s3)  # [B,1024,14,14]
        s5 = self.stage5(s4)  # [B,2048,7,7]
        return [s1, s2, s3, s4, s5]  # 返回多级特征


class SymmetricDecoder(nn.Module):
    def __init__(self, img_size=224):
        super().__init__()
        # 上采样路径（通道数递减）
        self.up1 = nn.Sequential(  # 输入2048@7x7 → 输出1024@14x14
            nn.ConvTranspose2d(2048, 1024, kernel_size=3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(1024), nn.ReLU()
        )
        self.up2 = nn.Sequential(  # 1024+1024 → 512@28x28
            nn.ConvTranspose2d(2048, 512, kernel_size=3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(512), nn.ReLU()
        )
        self.up3 = nn.Sequential(  # 512+512 → 256@56x56
            nn.ConvTranspose2d(1024, 256, kernel_size=3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(256), nn.ReLU()
        )
        self.up4 = nn.Sequential(  # 256+256 → 64@112x112
            nn.ConvTranspose2d(512, 64, kernel_size=3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(64), nn.ReLU()
        )
        self.final = nn.Sequential(  # 64+64 → 3@224x224
            nn.ConvTranspose2d(128, 3, kernel_size=3, stride=2, padding=1, output_padding=1), nn.Tanh()  # 输出归一化到[-1,1]
        )

    def forward(self, feats):
        s1, s2, s3, s4, s5 = feats
        # print(s1.shape, s2.shape, s3.shape, s4.shape, s5.shape)  # 打印各阶段特征形状
        # 跳跃连接：解码器输入 = 上采样输出 + 同尺度编码器特征
        x = self.up1(s5)  # [B,1024,14,14]
        x = torch.cat([x, s4], dim=1)  # 与Stage4特征拼接 → [B,2048,14,14]
        x = self.up2(x)  # [B,512,28,28]
        x = torch.cat([x, s3], dim=1)  # 与Stage3特征拼接 → [B,1024,28,28]
        x = self.up3(x)  # [B,256,56,56]
        x = torch.cat([x, s2], dim=1)  # 与Stage2特征拼接 → [B,512,56,56]
        x = self.up4(x)  # [B,64,112,112]

        s1_up = F.interpolate(s1, scale_factor=2, mode="bilinear", align_corners=False)  # [B,64,112,112]
        x = torch.cat([x, s1_up], dim=1)  # 与Stage1特征拼接 → [B,128,112,112]
        x = self.final(x)  # [B,3,224,224]
        return x


class ResNet50AutoEncoder(nn.Module):
    def __init__(self, img_size=224, pretrained_path=None):
        super().__init__()
        self.encoder = ResNet50Encoder(pretrained_path)
        self.decoder = SymmetricDecoder(img_size)

    def forward(self, x):
        feats = self.encoder(x)  # 获取多级编码特征
        recon = self.decoder(feats)  # 对称解码重建
        return recon





#############################
#  多模态网络架构
#############################
# ===== Inspired Block =====
class FFNBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim * 2)
        self.linear2 = nn.Linear(dim * 2, dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = F.gelu(self.linear1(x))
        x = self.linear2(x)
        x = self.norm2(x + residual)
        return x


# ===== 更大 Res-MLP 网络结构 =====
class ResMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=512):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.block1 = FFNBlock(hidden_dim)
        self.block2 = FFNBlock(hidden_dim)
        self.block3 = FFNBlock(hidden_dim)

    def forward(self, x):

        x = F.gelu(self.fc_in(x))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        return x


#############################
# 2. 多模态网络架构
#############################
# ===== Mamba Inspired Block =====
class MambaBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim * 2)
        self.linear2 = nn.Linear(dim * 2, dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = F.gelu(self.linear1(x))
        x = self.linear2(x)
        x = self.norm2(x + residual)
        return x


# ===== 更大 Mamba-MLP 网络结构 =====
class ResMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, 512)
        self.block1 = MambaBlock(512)
        self.block2 = MambaBlock(512)
        self.block3 = MambaBlock(512)

    def forward(self, x):
        x = F.gelu(self.fc_in(x))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        return x


class Origin_ResNet_MultiModalNet_CRP(nn.Module):
    def __init__(self, num_features):
        super().__init__()

        # 图像分支 - 使用预训练的ResNet
        self.image_branch = resnet50(pretrained_path="./checkpoints/resnet50-19c8e357.pth")


        # 替换最后的全连接层
        num_ftrs = self.image_branch.fc.in_features
        self.image_branch.fc = nn.Sequential(nn.Linear(num_ftrs, 512), nn.ReLU(), nn.Dropout(0.05))

        # 物理特征分支 - 改进的ResMLP
        self.feature_branch = ResMLP(num_features)

        # 融合模块
        self.fusion = nn.Sequential(
            nn.Linear(512 + 512, 256),  # 图像特征 + 物理特征
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.05),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 1),
        )

        # 注意力机制
        self.attention = nn.Sequential(nn.Linear(512 + 512, 128), nn.Tanh(), nn.Linear(128, 2), nn.Softmax(dim=1))

    def forward(self, image, features):
        # 图像特征提取
        img_features = self.image_branch(image)

        # 物理特征提取
        phy_features = self.feature_branch(features)

        # 特征融合
        combined = torch.cat((img_features, phy_features), dim=1)

        # 注意力加权
        attn_weights = self.attention(combined)

        # 应用注意力权重
        img_weighted = img_features * attn_weights[:, 0].unsqueeze(1)
        phy_weighted = phy_features * attn_weights[:, 1].unsqueeze(1)

        # 拼接加权特征
        fused = torch.cat((img_weighted, phy_weighted), dim=1)  # 形状为 [batch_size, 1024]

        # 回归输出
        output = self.fusion(fused)


        # 返回输出和中间特征
        return output, img_features, phy_features, attn_weights


class Origin_ResNet_MultiModalNet(nn.Module):
    def __init__(self, num_features):
        super().__init__()

        # 图像分支 - 使用预训练的ResNet
        self.image_branch = resnet50(pretrained_path="./checkpoints/resnet50-19c8e357.pth")

        # 替换最后的全连接层
        num_ftrs = self.image_branch.fc.in_features
        self.image_branch.fc = nn.Sequential(nn.Linear(num_ftrs, 512))

        # 物理特征分支 - 改进的ResMLP
        self.feature_branch = ResMLP(num_features)

        # 融合模块
        self.fusion = nn.Sequential(
            nn.Linear(1024, 256),  # 图像特征 + 物理特征
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.05),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 1),
        )

        # 注意力机制
        self.attention = nn.Sequential(nn.Linear(1024, 128), nn.Tanh(), nn.Linear(128, 2), nn.Softmax(dim=1))
        # self.freeze_model()

    def freeze_model(self):
        # 将image_branch冻结
        for param in self.image_branch.parameters():
            param.requires_grad = False

    def forward(self, image, features):
        # 图像特征提取
        img_features = self.image_branch(image)

        # 物理特征提取
        phy_features = self.feature_branch(features)

        # 特征融合
        combined = torch.cat((img_features, phy_features), dim=1)

        # 注意力加权
        attn_weights = self.attention(combined)

        # 应用注意力权重
        img_weighted = img_features * attn_weights[:, 0].unsqueeze(1)
        phy_weighted = phy_features * attn_weights[:, 1].unsqueeze(1)

        # 拼接加权特征
        fused = torch.cat((img_weighted, phy_weighted), dim=1)  # 形状为 [batch_size, 1024]

        # 回归输出
        output = self.fusion(fused)
        # print(attn_weights)

        # 返回输出和中间特征
        return output, img_features, phy_features, attn_weights


class ResNet_MultiModalNet(nn.Module):
    def __init__(self, num_features, pretrained_path, device):
        super().__init__()

        # 图像分支 - 使用预训练的ResNet

        self.image_branch = ResNet50Encoder(pretrained_path=None)
        self.image_branch.load_state_dict(torch.load(pretrained_path, map_location=device))
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(2048, 1024),  # 适配原编码器输出维度
        )

        # 物理特征分支 - 改进的ResMLP
        self.feature_branch = ResMLP(num_features, hidden_dim=1024)

        # 融合模块
        self.fusion = nn.Sequential(
            nn.Linear(2048, 512),  # 图像特征 + 物理特征
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.05),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 1),
        )

        # 注意力机制
        self.attention = nn.Sequential(nn.Linear(2048, 256), nn.Tanh(), nn.Linear(256, 2), nn.Softmax(dim=1))  # 原为2048

    def forward(self, image, features):
        # 图像特征提取
        img_features = self.image_branch(image)[-1]  # 取Stage5输出 [B,2048,7,7]
        img_features = self.avg_pool(img_features)

        img_features = self.fc(img_features.reshape(img_features.size(0), -1))
        # img_features = self.image_branch(image)

        # 物理特征提取
        phy_features = self.feature_branch(features)

        # 特征融合
        combined = torch.cat((img_features, phy_features), dim=1)
        # combined = img_features + phy_features  # 逐元素相加 [batch, 1024]

        # 注意力加权
        attn_weights = self.attention(combined)

        # 应用注意力权重
        img_weight = img_features * attn_weights[:, 0].unsqueeze(1)
        phy_weight = phy_features * attn_weights[:, 1].unsqueeze(1)

        # 拼接加权特征
        weighted_fusion = torch.cat((img_weight, phy_weight), dim=1)  # 形状为 [batch_size, 1024]
        # weighted_fusion = (img_features * img_weight) + (phy_features * phy_weight)

        # 回归输出
        output = self.fusion(weighted_fusion)
        # print(attn_weights)

        # 返回输出和中间特征
        return output, img_features, phy_features, attn_weights


class ResNet_MultiModalNet_CRP(nn.Module):
    def __init__(self, num_features, pretrained_path, device):
        super().__init__()

        # 图像分支 - 使用预训练的ResNet



        self.image_branch = ResNet50Encoder(pretrained_path=None)
        self.image_branch.load_state_dict(torch.load(pretrained_path, map_location=device))
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Linear(2048, 512),  # 适配原编码器输出维度
            # nn.ReLU(),
            # nn.Dropout(0.5),
        )

        # 物理特征分支 - 改进的ResMLP
        self.feature_branch = ResMLP(num_features, hidden_dim=512)

        # 融合模块
        self.fusion = nn.Sequential(
            nn.Linear(1024, 256),  # 图像特征 + 物理特征
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.05),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, 1),
        )

        # 注意力机制
        self.attention = nn.Sequential(nn.Linear(1024, 128), nn.Tanh(), nn.Linear(128, 2), nn.Softmax(dim=1))  # 原为2048

    def forward(self, image, features):
        # 图像特征提取
        img_features = self.image_branch(image)[-1]  # 取Stage5输出 [B,2048,7,7]
        img_features = self.avg_pool(img_features)

        img_features = self.fc(img_features.reshape(img_features.size(0), -1))
        

        # 物理特征提取
        phy_features = self.feature_branch(features)
       
        # 特征融合
        combined = torch.cat((img_features, phy_features), dim=1)
        # combined = img_features + phy_features  # 逐元素相加 [batch, 1024]

        # 注意力加权
        attn_weights = self.attention(combined)

        # 应用注意力权重
        img_weight = img_features * attn_weights[:, 0].unsqueeze(1)
        phy_weight = phy_features * attn_weights[:, 1].unsqueeze(1)

        # 拼接加权特征
        weighted_fusion = torch.cat((img_weight, phy_weight), dim=1)  # 形状为 [batch_size, 1024]
        

        # 回归输出
        output = self.fusion(weighted_fusion)
        

        # 返回输出和中间特征
        return output, img_features, phy_features, attn_weights


class Classifier_MultiModalNet(nn.Module):
    def __init__(self, num_features, pretrained_path, device, num_classes=4, original=False):
        super().__init__()
        self.original = original
        # 图像分支 - 使用预训练的ResNet
        if self.original:
            # 图像分支 - 使用预训练的ResNet
            self.image_branch = resnet50(pretrained_path="./checkpoints/resnet50-19c8e357.pth")

            # 替换最后的全连接层
            num_ftrs = self.image_branch.fc.in_features
            self.image_branch.fc = nn.Sequential(nn.Linear(num_ftrs, 1024))

        else:

            self.image_branch = ResNet50Encoder(pretrained_path=None)
            self.image_branch.load_state_dict(torch.load(pretrained_path, map_location=device))
            self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Sequential(
                nn.Linear(2048, 1024),  # 适配原编码器输出维度
            )

        # 物理特征分支 - 改进的ResMLP
        self.feature_branch = ResMLP(num_features, hidden_dim=1024)

        # 融合模块
        self.fusion = nn.Sequential(
            nn.Linear(2048, 512),  # 图像特征 + 物理特征
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.05),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Linear(128, num_classes),  # 分类输出
        )

        # 注意力机制
        self.attention = nn.Sequential(nn.Linear(2048, 256), nn.Tanh(), nn.Linear(256, 2), nn.Softmax(dim=1))  # 原为2048

    def forward(self, image, features):

        # 图像特征提取v
        if self.original:
            img_features = self.image_branch(image)
        else:
            img_features = self.image_branch(image)[-1]  # 取Stage5输出 [B,2048,7,7]
            img_features = self.avg_pool(img_features)

            img_features = self.fc(img_features.reshape(img_features.size(0), -1))

        # 物理特征提取
        phy_features = self.feature_branch(features)

        # 特征融合
        combined = torch.cat((img_features, phy_features), dim=1)
        

        # 注意力加权
        attn_weights = self.attention(combined)

        # 应用注意力权重
        img_weight = img_features * attn_weights[:, 0].unsqueeze(1)
        phy_weight = phy_features * attn_weights[:, 1].unsqueeze(1)

        # 拼接加权特征
        weighted_fusion = torch.cat((img_weight, phy_weight), dim=1)  # 形状为 [batch_size, 1024]
        

        # 回归输出
        output = self.fusion(weighted_fusion)
        # print(attn_weights)

        # 返回输出和中间特征
        return output, img_features, phy_features, attn_weights

