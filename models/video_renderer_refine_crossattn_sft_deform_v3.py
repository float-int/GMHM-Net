import torch
import torch.nn as nn
from torch.nn import functional as F

try:
    from torchvision.ops import DeformConv2d as TorchvisionDeformConv2d
except Exception:
    TorchvisionDeformConv2d = None


class AdaINLayer(nn.Module):
    def __init__(self, input_nc, modulation_nc):
        super().__init__()
        self.instance_norm = nn.InstanceNorm2d(input_nc, affine=False)
        nhidden = 128
        self.mlp_shared = nn.Sequential(nn.Linear(modulation_nc, nhidden, bias=True), nn.ReLU(inplace=False))
        self.mlp_gamma = nn.Linear(nhidden, input_nc, bias=True)
        self.mlp_beta = nn.Linear(nhidden, input_nc, bias=True)

    def forward(self, input_tensor, modulation_input):
        normalized = self.instance_norm(input_tensor)
        modulation_input = modulation_input.view(modulation_input.size(0), -1)
        actv = self.mlp_shared(modulation_input)
        gamma = self.mlp_gamma(actv).view(actv.size(0), -1, 1, 1)
        beta = self.mlp_beta(actv).view(actv.size(0), -1, 1, 1)
        return normalized * (1 + gamma) + beta


class AdaIN(nn.Module):
    def __init__(self, input_channel, modulation_channel, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv_1 = nn.Conv2d(
            input_channel, input_channel, kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.conv_2 = nn.Conv2d(
            input_channel, input_channel, kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.leaky_relu = nn.LeakyReLU(0.2, inplace=False)
        self.adain_layer_1 = AdaINLayer(input_channel, modulation_channel)
        self.adain_layer_2 = AdaINLayer(input_channel, modulation_channel)

    def forward(self, x, modulation):
        x = self.adain_layer_1(x, modulation)
        x = self.leaky_relu(x)
        x = self.conv_1(x)
        x = self.adain_layer_2(x, modulation)
        x = self.leaky_relu(x)
        x = self.conv_2(x)
        return x


class Conv2d(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride, padding, residual=False, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.conv_block = nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size, stride, padding), nn.BatchNorm2d(cout)
        )
        self.act = nn.ReLU(inplace=False)
        self.residual = residual

    def forward(self, x):
        out = self.conv_block(x)
        if self.residual:
            out = out + x
        return self.act(out)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.act(x + self.block(x))


class AudioGate(nn.Module):
    def __init__(self, channels, audio_dim=512, hidden_dim=256, gate_scale=1.0):
        super().__init__()
        self.gate_scale = float(gate_scale)
        self.mlp = nn.Sequential(
            nn.Linear(audio_dim, hidden_dim), nn.ReLU(inplace=False), nn.Linear(hidden_dim, channels * 2)
        )

    def forward(self, x, audio_feat):
        if audio_feat.dim() == 3:
            audio_feat = audio_feat.mean(dim=1)
        params = self.mlp(audio_feat)
        gamma, beta = torch.chunk(params, 2, dim=1)
        gamma = torch.sigmoid(gamma).unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + self.gate_scale * gamma) + self.gate_scale * beta


class CrossAttention2d(nn.Module):
    """Pool context tokens before attention to bound the spatial memory cost."""

    def __init__(self, query_dim, context_dim, hidden_dim=None, pool_size=8, attn_scale=1.0):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(32, query_dim // 4)
        self.attn_scale = float(attn_scale)
        self.query_proj = nn.Conv2d(query_dim, hidden_dim, kernel_size=1)
        self.key_proj = nn.Conv2d(context_dim, hidden_dim, kernel_size=1)
        self.value_proj = nn.Conv2d(context_dim, query_dim, kernel_size=1)
        self.out_proj = nn.Conv2d(query_dim, query_dim, kernel_size=1)
        self.pool_size = pool_size
        self.scale = hidden_dim**-0.5

    def forward(self, x, context):
        b, c, h, w = x.shape
        q = self.query_proj(x).flatten(2).transpose(1, 2)

        pooled_context = F.adaptive_avg_pool2d(context, (self.pool_size, self.pool_size))
        k = self.key_proj(pooled_context).flatten(2)
        v = self.value_proj(pooled_context).flatten(2).transpose(1, 2)

        attn = torch.softmax(torch.bmm(q, k) * self.scale, dim=-1)
        out = torch.bmm(attn, v).transpose(1, 2).reshape(b, c, h, w)
        out = self.out_proj(out)
        return x + self.attn_scale * out


class LightSFTLayer(nn.Module):
    def __init__(
        self,
        input_channel,
        modulation_channel,
        hidden_size=128,
        kernel_size=3,
        stride=1,
        padding=1,
        use_norm=True,
        sft_scale=1.0,
    ):
        super().__init__()
        self.sft_scale = float(sft_scale)
        self.norm = nn.InstanceNorm2d(input_channel, affine=False) if use_norm else nn.Identity()
        hidden_size = min(hidden_size, max(32, input_channel // 2))

        self.condition_encoder = nn.Sequential(
            nn.Conv2d(
                modulation_channel,
                hidden_size,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=True,
            ),
            nn.SiLU(inplace=False),
            nn.Conv2d(hidden_size, hidden_size, kernel_size=kernel_size, stride=1, padding=padding, bias=True),
            nn.SiLU(inplace=False),
        )
        self.gamma = nn.Conv2d(
            hidden_size, input_channel, kernel_size=kernel_size, stride=1, padding=padding, bias=True
        )
        self.beta = nn.Conv2d(
            hidden_size, input_channel, kernel_size=kernel_size, stride=1, padding=padding, bias=True
        )

        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def forward(self, input_tensor, modulation):
        if modulation.shape[2:] != input_tensor.shape[2:]:
            modulation = F.interpolate(
                modulation, size=input_tensor.shape[2:], mode="bilinear", align_corners=False
            )

        normalized = self.norm(input_tensor)
        cond = self.condition_encoder(modulation)
        gamma = self.gamma(cond)
        beta = self.beta(cond)
        return normalized * (1.0 + self.sft_scale * gamma) + self.sft_scale * beta


class LightSFT(nn.Module):
    def __init__(
        self,
        num_channel,
        num_channel_modulation,
        hidden_size=128,
        kernel_size=3,
        stride=1,
        padding=1,
        sft_scale=1.0,
    ):
        super().__init__()
        hidden_size = min(hidden_size, max(32, num_channel // 2))
        self.sft_1 = LightSFTLayer(
            num_channel,
            num_channel_modulation,
            hidden_size,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            use_norm=True,
            sft_scale=sft_scale,
        )
        self.conv_1 = nn.Conv2d(
            num_channel, num_channel, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn_1 = nn.BatchNorm2d(num_channel)

        self.sft_2 = LightSFTLayer(
            num_channel,
            num_channel_modulation,
            hidden_size,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            use_norm=True,
            sft_scale=sft_scale,
        )
        self.conv_2 = nn.Conv2d(
            num_channel, num_channel, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn_2 = nn.BatchNorm2d(num_channel)
        self.act = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, input_tensor, modulations):
        residual = input_tensor
        x = self.sft_1(input_tensor, modulations)
        x = self.act(x)
        x = self.bn_1(self.conv_1(x))
        x = x + residual

        residual = x
        x = self.sft_2(x, modulations)
        x = self.act(x)
        x = self.bn_2(self.conv_2(x))
        x = x + residual
        return x


class DeformableConvBlock(nn.Module):
    """Use a regular convolution when torchvision deformable convolution is unavailable."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, offset_scale=1.0):
        super().__init__()
        self.offset_scale = float(offset_scale)
        self.use_deform = TorchvisionDeformConv2d is not None
        k = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.offset_conv = nn.Conv2d(
            in_channels, 2 * k * k, kernel_size=kernel_size, stride=stride, padding=padding, bias=True
        )
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

        if self.use_deform:
            self.conv = TorchvisionDeformConv2d(
                in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
            )
        else:
            self.conv = nn.Conv2d(
                in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False
            )

        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, x):
        if self.use_deform:
            offset = self.offset_scale * self.offset_conv(x)
            x = self.conv(x, offset)
        else:
            x = self.conv(x)
        x = self.bn(x)
        return self.act(x)


class DeformableSFT(nn.Module):
    def __init__(
        self,
        num_channel,
        num_channel_modulation,
        hidden_size=128,
        kernel_size=3,
        stride=1,
        padding=1,
        sft_scale=1.0,
        deform_offset_scale=1.0,
    ):
        super().__init__()
        hidden_size = min(hidden_size, max(32, num_channel // 2))

        self.sft_1 = LightSFTLayer(
            num_channel,
            num_channel_modulation,
            hidden_size,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            use_norm=True,
            sft_scale=sft_scale,
        )
        self.deform_1 = DeformableConvBlock(
            num_channel,
            num_channel,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            offset_scale=deform_offset_scale,
        )

        self.sft_2 = LightSFTLayer(
            num_channel,
            num_channel_modulation,
            hidden_size,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            use_norm=True,
            sft_scale=sft_scale,
        )
        self.deform_2 = DeformableConvBlock(
            num_channel,
            num_channel,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            offset_scale=deform_offset_scale,
        )

        self.act = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, input_tensor, modulations):
        residual = input_tensor
        x = self.sft_1(input_tensor, modulations)
        x = self.act(x)
        x = self.deform_1(x)
        x = x + residual

        residual = x
        x = self.sft_2(x, modulations)
        x = self.act(x)
        x = self.deform_2(x)
        x = x + residual
        return x


class FlowRefineBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=False),
            ResBlock(128),
            ResBlock(128),
        )
        self.delta_flow = nn.Conv2d(128, 2, kernel_size=3, stride=1, padding=1)
        self.delta_weight = nn.Conv2d(128, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        feat = self.refine(x)
        return self.delta_flow(feat), self.delta_weight(feat)


class SketchEncoder(nn.Module):
    def __init__(self, in_channels=15):
        super().__init__()
        self.high = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            ResBlock(32),
        )
        self.low = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=False),
            ResBlock(64),
        )

    def forward(self, x):
        high = self.high(x)
        low = self.low(high)
        return high, low


def downsample(x, size):
    if len(x.size()) == 5:
        size = (x.size(2), size[0], size[1])
        return F.interpolate(x, size=size, mode="nearest")
    return F.interpolate(x, size=size, mode="nearest")


def convert_flow_to_deformation(flow):
    b, c, h, w = flow.shape
    flow_norm = 2 * torch.cat([flow[:, :1, ...] / (w - 1), flow[:, 1:, ...] / (h - 1)], 1)
    grid = make_coordinate_grid(flow)
    deformation = grid + flow_norm.permute(0, 2, 3, 1)
    return deformation


def make_coordinate_grid(flow):
    b, c, h, w = flow.shape
    x = torch.arange(w).to(flow)
    y = torch.arange(h).to(flow)
    x = 2 * (x / (w - 1)) - 1
    y = 2 * (y / (h - 1)) - 1
    yy = y.view(-1, 1).repeat(1, w)
    xx = x.view(1, -1).repeat(h, 1)
    meshed = torch.cat([xx.unsqueeze(2), yy.unsqueeze(2)], 2)
    meshed = meshed.expand(b, -1, -1, -1)
    return meshed


def warping(source_image, deformation):
    _, h_old, w_old, _ = deformation.shape
    _, _, h, w = source_image.shape
    if h_old != h or w_old != w:
        deformation = deformation.permute(0, 3, 1, 2)
        deformation = F.interpolate(deformation, size=(h, w), mode="bilinear", align_corners=False)
        deformation = deformation.permute(0, 2, 3, 1)
    return F.grid_sample(source_image, deformation, align_corners=False)


class DenseFlowNetwork(nn.Module):
    """Warp each reference and combine the results using learned spatial weights."""

    def __init__(
        self,
        num_channel=6,
        num_channel_modulation=3 * 5,
        hidden_size=256,
        flow_sft_scale=1.0,
        deform_offset_scale=1.0,
        delta_flow_scale=1.0,
        delta_weight_scale=1.0,
    ):
        super().__init__()
        self.delta_flow_scale = float(delta_flow_scale)
        self.delta_weight_scale = float(delta_weight_scale)

        self.conv1 = nn.Conv2d(num_channel, 32, kernel_size=7, stride=1, padding=3)
        self.conv1_bn = nn.BatchNorm2d(num_features=32, affine=True)
        self.conv1_relu = nn.ReLU(inplace=False)

        self.conv2 = nn.Conv2d(32, 256, kernel_size=3, stride=2, padding=1)
        self.conv2_bn = nn.BatchNorm2d(num_features=256, affine=True)
        self.conv2_relu = nn.ReLU(inplace=False)

        self.spade_layer_1 = DeformableSFT(
            256,
            num_channel_modulation,
            hidden_size,
            sft_scale=flow_sft_scale,
            deform_offset_scale=deform_offset_scale,
        )
        self.spade_layer_2 = DeformableSFT(
            256,
            num_channel_modulation,
            hidden_size,
            sft_scale=flow_sft_scale,
            deform_offset_scale=deform_offset_scale,
        )
        self.pixel_shuffle_1 = nn.PixelShuffle(2)
        self.spade_layer_4 = DeformableSFT(
            64,
            num_channel_modulation,
            hidden_size,
            sft_scale=flow_sft_scale,
            deform_offset_scale=deform_offset_scale,
        )

        self.conv_flow = nn.Conv2d(64, 2, kernel_size=7, stride=1, padding=3)
        self.conv_weight = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=7, stride=1, padding=3),
            nn.ReLU(inplace=False),
            nn.Conv2d(32, 1, kernel_size=7, stride=1, padding=3),
            nn.Sigmoid(),
        )

        self.sketch_encoder = SketchEncoder(in_channels=num_channel_modulation)
        self.refine_block = FlowRefineBlock(in_channels=32 + 32 + 32 + 1)

    def forward(self, ref_N_frame_img, ref_N_frame_sketch, T_driving_sketch):
        ref_N = ref_N_frame_img.size(1)
        driving_sketch = torch.cat([T_driving_sketch[:, i] for i in range(T_driving_sketch.size(1))], dim=1)
        sketch_high, _ = self.sketch_encoder(driving_sketch)

        wrapped_h1_sum, wrapped_h2_sum, wrapped_ref_sum = 0.0, 0.0, 0.0
        softmax_denominator = 0.0
        T = 1

        for ref_idx in range(ref_N):
            ref_img = ref_N_frame_img[:, ref_idx]
            ref_img = ref_img.unsqueeze(1).expand(-1, T, -1, -1, -1)
            ref_img = torch.cat([ref_img[i] for i in range(ref_img.size(0))], dim=0)

            ref_sketch = ref_N_frame_sketch[:, ref_idx]
            ref_sketch = ref_sketch.unsqueeze(1).expand(-1, T, -1, -1, -1)
            ref_sketch = torch.cat([ref_sketch[i] for i in range(ref_sketch.size(0))], dim=0)

            flow_module_input = torch.cat((ref_img, ref_sketch), dim=1)

            h1 = self.conv1_relu(self.conv1_bn(self.conv1(flow_module_input)))
            h2 = self.conv2_relu(self.conv2_bn(self.conv2(h1)))

            downsample_64 = downsample(driving_sketch, (h2.size(2), h2.size(3)))
            spade_feat = self.spade_layer_1(h2, downsample_64)
            spade_feat = self.spade_layer_2(spade_feat, downsample_64)
            spade_feat = self.pixel_shuffle_1(spade_feat)
            spade_feat = self.spade_layer_4(spade_feat, driving_sketch)

            coarse_flow = self.conv_flow(spade_feat)
            coarse_weight = self.conv_weight(spade_feat)

            coarse_deformation = convert_flow_to_deformation(coarse_flow)
            coarse_wrapped_h1 = warping(h1, coarse_deformation)

            # Refine the coarse warp using the target sketch and reference features.
            refine_input = torch.cat([h1, coarse_wrapped_h1, sketch_high, coarse_weight], dim=1)
            delta_flow, delta_weight = self.refine_block(refine_input)
            output_flow = coarse_flow + self.delta_flow_scale * delta_flow
            output_weight = torch.sigmoid(coarse_weight + self.delta_weight_scale * delta_weight)

            deformation = convert_flow_to_deformation(output_flow)
            wrapped_h1 = warping(h1, deformation)
            wrapped_h2 = warping(h2, deformation)
            wrapped_ref = warping(ref_img, deformation)

            softmax_denominator = softmax_denominator + output_weight
            wrapped_h1_sum = wrapped_h1_sum + wrapped_h1 * output_weight
            wrapped_h2_sum = wrapped_h2_sum + wrapped_h2 * downsample(
                output_weight, (wrapped_h2.size(2), wrapped_h2.size(3))
            )
            wrapped_ref_sum = wrapped_ref_sum + wrapped_ref * output_weight

        softmax_denominator = softmax_denominator + 1e-5
        wrapped_h1_sum = wrapped_h1_sum / softmax_denominator
        wrapped_h2_sum = wrapped_h2_sum / downsample(
            softmax_denominator, (wrapped_h2_sum.size(2), wrapped_h2_sum.size(3))
        )
        wrapped_ref_sum = wrapped_ref_sum / softmax_denominator
        return wrapped_h1_sum, wrapped_h2_sum, wrapped_ref_sum


class TranslationNetwork(nn.Module):
    """Synthesize the face from the masked frame, sketches, warped features and audio."""

    def __init__(
        self,
        translation_sft_scale=1.0,
        cross_attn_scale=1.0,
        ref_attn_scale=1.0,
        audio_gate_scale=1.0,
        use_residual_alpha=False,
        residual_scale=0.25,
        lower_start_ratio=0.50,
        lower_blend_ratio=0.10,
    ):
        super().__init__()
        self.use_residual_alpha = bool(use_residual_alpha)
        self.residual_scale = float(residual_scale)
        self.lower_start_ratio = float(lower_start_ratio)
        self.lower_blend_ratio = float(lower_blend_ratio)
        self.audio_encoder = nn.Sequential(
            Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(32, 32, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(32, 64, kernel_size=3, stride=(3, 1), padding=1),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 64, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(64, 128, kernel_size=3, stride=3, padding=1),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 128, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(128, 256, kernel_size=3, stride=(3, 2), padding=1),
            Conv2d(256, 256, kernel_size=3, stride=1, padding=1, residual=True),
            Conv2d(256, 512, kernel_size=3, stride=1, padding=0),
            Conv2d(512, 512, kernel_size=1, stride=1, padding=0),
        )

        self.conv1 = nn.Conv2d(
            in_channels=3 + 3 * 5, out_channels=32, kernel_size=7, stride=1, padding=3, bias=False
        )
        self.conv1_bn = nn.BatchNorm2d(num_features=32, affine=True)
        self.conv1_relu = nn.ReLU(inplace=False)
        self.enc_res1 = ResBlock(32)

        self.conv2 = nn.Conv2d(in_channels=32, out_channels=256, kernel_size=3, stride=2, padding=1, bias=False)
        self.conv2_bn = nn.BatchNorm2d(num_features=256, affine=True)
        self.conv2_relu = nn.ReLU(inplace=False)
        self.enc_res2 = ResBlock(256)

        self.attn_1 = CrossAttention2d(query_dim=256, context_dim=256, attn_scale=cross_attn_scale)
        self.spade_1 = LightSFT(num_channel=256, num_channel_modulation=256, sft_scale=translation_sft_scale)
        self.adain_1 = AdaIN(256, 512)
        self.audio_gate_1 = AudioGate(256, audio_dim=512, gate_scale=audio_gate_scale)
        self.pixel_shuffle_1 = nn.PixelShuffle(upscale_factor=2)

        self.attn_2 = CrossAttention2d(query_dim=64, context_dim=32, attn_scale=cross_attn_scale)
        self.spade_2 = LightSFT(num_channel=64, num_channel_modulation=32, sft_scale=translation_sft_scale)
        self.adain_2 = AdaIN(input_channel=64, modulation_channel=512)
        self.audio_gate_2 = AudioGate(64, audio_dim=512, gate_scale=audio_gate_scale)
        self.ref_attn = CrossAttention2d(query_dim=64, context_dim=3, hidden_dim=32, attn_scale=ref_attn_scale)
        self.spade_3 = LightSFT(num_channel=64, num_channel_modulation=3, sft_scale=translation_sft_scale)

        self.skip_proj = nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0)
        self.out_refine = nn.Sequential(ResBlock(64), ResBlock(64))

        self.leaky_relu = nn.LeakyReLU(0.2, inplace=False)
        self.conv_last = nn.Conv2d(
            in_channels=64, out_channels=3, kernel_size=7, stride=1, padding=3, bias=False
        )
        if self.use_residual_alpha:
            self.alpha_last = nn.Conv2d(in_channels=64, out_channels=1, kernel_size=7, stride=1, padding=3)
            nn.init.zeros_(self.alpha_last.weight)
            nn.init.constant_(self.alpha_last.bias, -2.0)
        self.sigmoid = nn.Sigmoid()

    def lower_face_mask(self, x):
        b, _, h, w = x.shape
        y = torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype).view(1, 1, h, 1)
        blend = max(self.lower_blend_ratio, 1e-6)
        mask = ((y - self.lower_start_ratio) / blend).clamp(0.0, 1.0)
        return mask.expand(b, 1, h, w)

    def forward(self, translation_input, wrapped_ref, wrapped_h1, wrapped_h2, T_mels):
        T_mels = torch.cat([T_mels[i] for i in range(T_mels.size(0))], dim=0)

        x_high = self.conv1_relu(self.conv1_bn(self.conv1(translation_input)))
        x_high = self.enc_res1(x_high)
        x = self.conv2_relu(self.conv2_bn(self.conv2(x_high)))
        x = self.enc_res2(x)

        audio_feature = self.audio_encoder(T_mels).squeeze(-1).permute(0, 2, 1)

        x = self.attn_1(x, wrapped_h2)
        x = self.spade_1(x, wrapped_h2)
        x = self.adain_1(x, audio_feature)
        x = self.audio_gate_1(x, audio_feature)
        x = self.pixel_shuffle_1(x)

        x = x + self.skip_proj(x_high)
        x = self.attn_2(x, wrapped_h1)
        x = self.spade_2(x, wrapped_h1)
        x = self.adain_2(x, audio_feature)
        x = self.audio_gate_2(x, audio_feature)
        x = self.ref_attn(x, wrapped_ref)
        x = self.spade_3(x, wrapped_ref)

        x = self.out_refine(x)
        x = self.leaky_relu(x)
        rgb_logits = self.conv_last(x)
        if not self.use_residual_alpha:
            return self.sigmoid(rgb_logits)

        input_face = translation_input[:, :3]
        lower_mask = self.lower_face_mask(rgb_logits)
        residual = torch.tanh(rgb_logits) * self.residual_scale
        alpha = torch.sigmoid(self.alpha_last(x)) * lower_mask
        residual_face = (wrapped_ref + residual).clamp(0.0, 1.0)
        lower_face = wrapped_ref * (1.0 - alpha) + residual_face * alpha
        return input_face * (1.0 - lower_mask) + lower_face * lower_mask


class Renderer(nn.Module):
    def __init__(
        self,
        style_weight=250.0,
        flow_sft_scale=1.0,
        translation_sft_scale=1.0,
        deform_offset_scale=1.0,
        delta_flow_scale=1.0,
        delta_weight_scale=1.0,
        cross_attn_scale=1.0,
        ref_attn_scale=1.0,
        audio_gate_scale=1.0,
        use_residual_alpha=False,
        residual_scale=0.25,
        lower_start_ratio=0.50,
        lower_blend_ratio=0.10,
    ):
        super().__init__()
        self.style_weight = style_weight
        self.flow_module = DenseFlowNetwork(
            flow_sft_scale=flow_sft_scale,
            deform_offset_scale=deform_offset_scale,
            delta_flow_scale=delta_flow_scale,
            delta_weight_scale=delta_weight_scale,
        )
        self.translation = TranslationNetwork(
            translation_sft_scale=translation_sft_scale,
            cross_attn_scale=cross_attn_scale,
            ref_attn_scale=ref_attn_scale,
            audio_gate_scale=audio_gate_scale,
            use_residual_alpha=use_residual_alpha,
            residual_scale=residual_scale,
            lower_start_ratio=lower_start_ratio,
            lower_blend_ratio=lower_blend_ratio,
        )
        self.perceptual = PerceptualLoss(
            network="vgg19", layers=["relu_1_1", "relu_2_1", "relu_3_1", "relu_4_1", "relu_5_1"], num_scales=2
        )

    def forward(self, face_frame_img, target_sketches, ref_N_frame_img, ref_N_frame_sketch, audio_mels):
        wrapped_h1, wrapped_h2, wrapped_ref = self.flow_module(
            ref_N_frame_img, ref_N_frame_sketch, target_sketches
        )

        target_sketches = torch.cat([target_sketches[:, i] for i in range(target_sketches.size(1))], dim=1)
        gt_face = torch.cat([face_frame_img[i] for i in range(face_frame_img.size(0))], dim=0)
        gt_mask_face = gt_face.clone()
        gt_mask_face[:, :, gt_mask_face.size(2) // 2 :, :] = 0

        translation_input = torch.cat([gt_mask_face, target_sketches], dim=1)
        generated_face = self.translation(translation_input, wrapped_ref, wrapped_h1, wrapped_h2, audio_mels)

        perceptual_gen_loss = self.perceptual(
            generated_face, gt_face, use_style_loss=True, weight_style_to_perceptual=self.style_weight
        ).mean()
        perceptual_warp_loss = self.perceptual(
            wrapped_ref, gt_face, use_style_loss=False, weight_style_to_perceptual=0.0
        ).mean()

        return (
            generated_face,
            wrapped_ref,
            torch.unsqueeze(perceptual_warp_loss, 0),
            torch.unsqueeze(perceptual_gen_loss, 0),
        )


def apply_imagenet_normalization(input_tensor):
    """Normalize using ImageNet mean and std."""
    normalized_input = (input_tensor + 1) / 2
    mean = normalized_input.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = normalized_input.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    output = (normalized_input - mean) / std
    return output


class _PerceptualNetwork(nn.Module):
    def __init__(self, network, layer_name_mapping, layers):
        super().__init__()
        assert isinstance(network, nn.Sequential), 'The network needs to be of type "nn.Sequential".'
        self.network = network
        self.layer_name_mapping = layer_name_mapping
        self.layers = layers
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        output = {}
        for i, layer in enumerate(self.network):
            x = layer(x)
            layer_name = self.layer_name_mapping.get(i, None)
            if layer_name in self.layers:
                output[layer_name] = x
        return output


def _vgg19(layers):
    from torchvision import models

    network = models.vgg19(pretrained=True).features
    layer_name_mapping = {
        1: "relu_1_1",
        3: "relu_1_2",
        6: "relu_2_1",
        8: "relu_2_2",
        11: "relu_3_1",
        13: "relu_3_2",
        15: "relu_3_3",
        17: "relu_3_4",
        20: "relu_4_1",
        22: "relu_4_2",
        24: "relu_4_3",
        26: "relu_4_4",
        29: "relu_5_1",
    }
    return _PerceptualNetwork(network, layer_name_mapping, layers)


class PerceptualLoss(nn.Module):
    def __init__(
        self,
        network="vgg19",
        layers="relu_4_1",
        weights=None,
        criterion="l1",
        resize=False,
        resize_mode="bilinear",
        instance_normalized=False,
        num_scales=1,
    ):
        super().__init__()
        if isinstance(layers, str):
            layers = [layers]
        if weights is None:
            weights = [1.0] * len(layers)
        elif isinstance(weights, (float, int)):
            weights = [weights]

        assert len(layers) == len(weights), (
            "The number of layers (%s) must be equal to the number of weights (%s)."
            % (len(layers), len(weights))
        )
        if network == "vgg19":
            self.model = _vgg19(layers)
        else:
            raise ValueError("Network %s is not recognized" % network)

        self.num_scales = num_scales
        self.layers = layers
        self.weights = weights
        if criterion == "l1":
            self.criterion = nn.L1Loss()
        elif criterion in ("l2", "mse"):
            self.criterion = nn.MSELoss()
        else:
            raise ValueError("Criterion %s is not recognized" % criterion)
        self.resize = resize
        self.resize_mode = resize_mode
        self.instance_normalized = instance_normalized

        print("Perceptual loss:")
        print("\tMode: {}".format(network))

    def forward(self, inp, target, mask=None, use_style_loss=False, weight_style_to_perceptual=0.0):
        self.model.eval()
        inp = apply_imagenet_normalization(inp)
        target = apply_imagenet_normalization(target)

        if self.resize:
            inp = F.interpolate(inp, mode=self.resize_mode, size=(256, 256), align_corners=False)
            target = F.interpolate(target, mode=self.resize_mode, size=(256, 256), align_corners=False)

        loss = 0
        style_loss = 0
        for scale in range(self.num_scales):
            input_features, target_features = self.model(inp), self.model(target)
            for layer, weight in zip(self.layers, self.weights):
                input_feature = input_features[layer]
                target_feature = target_features[layer].detach()

                if self.instance_normalized:
                    input_feature = F.instance_norm(input_feature)
                    target_feature = F.instance_norm(target_feature)

                if mask is not None:
                    mask_ = F.interpolate(mask, input_feature.shape[2:], mode="bilinear", align_corners=False)
                    input_feature = input_feature * mask_
                    target_feature = target_feature * mask_

                loss += weight * self.criterion(input_feature, target_feature)
                if use_style_loss and scale == 0:
                    style_loss += self.criterion(
                        self.compute_gram(input_feature), self.compute_gram(target_feature)
                    )

            if scale != self.num_scales - 1:
                inp = F.interpolate(
                    inp,
                    mode=self.resize_mode,
                    scale_factor=0.5,
                    align_corners=False,
                    recompute_scale_factor=True,
                )
                target = F.interpolate(
                    target,
                    mode=self.resize_mode,
                    scale_factor=0.5,
                    align_corners=False,
                    recompute_scale_factor=True,
                )

        if use_style_loss:
            return loss + style_loss * weight_style_to_perceptual
        return loss

    def compute_gram(self, x):
        b, ch, h, w = x.size()
        f = x.view(b, ch, w * h)
        f_t = f.transpose(1, 2)
        gram = f.bmm(f_t) / (h * w * ch)
        return gram
