# Vendored from the GigaTIME repository (scripts/archs.py), Apache License 2.0.
# https://github.com/prov-gigatime/GigaTIME
import torch
from torch import nn

__all__ = ['gigatime', 'GigaTIMEFlash', 'load_flash', 'CHANNEL_NAMES', 'KEEP_CHANNEL_INDICES', 'PROTEIN_CHANNEL_NAMES']


class VGGBlock(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, middle_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(middle_channels)
        self.conv2 = nn.Conv2d(middle_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        return out


class gigatime(nn.Module):
    def __init__(self, num_classes, input_channels=3, deep_supervision=False, **kwargs):
        super().__init__()

        nb_filter = [32, 64, 128, 256, 512]

        self.deep_supervision = deep_supervision

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.conv0_0 = VGGBlock(input_channels, nb_filter[0], nb_filter[0])
        self.conv1_0 = VGGBlock(nb_filter[0], nb_filter[1], nb_filter[1])
        self.conv2_0 = VGGBlock(nb_filter[1], nb_filter[2], nb_filter[2])
        self.conv3_0 = VGGBlock(nb_filter[2], nb_filter[3], nb_filter[3])
        self.conv4_0 = VGGBlock(nb_filter[3], nb_filter[4], nb_filter[4])

        self.conv0_1 = VGGBlock(nb_filter[0]+nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_1 = VGGBlock(nb_filter[1]+nb_filter[2], nb_filter[1], nb_filter[1])
        self.conv2_1 = VGGBlock(nb_filter[2]+nb_filter[3], nb_filter[2], nb_filter[2])
        self.conv3_1 = VGGBlock(nb_filter[3]+nb_filter[4], nb_filter[3], nb_filter[3])

        self.conv0_2 = VGGBlock(nb_filter[0]*2+nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_2 = VGGBlock(nb_filter[1]*2+nb_filter[2], nb_filter[1], nb_filter[1])
        self.conv2_2 = VGGBlock(nb_filter[2]*2+nb_filter[3], nb_filter[2], nb_filter[2])

        self.conv0_3 = VGGBlock(nb_filter[0]*3+nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_3 = VGGBlock(nb_filter[1]*3+nb_filter[2], nb_filter[1], nb_filter[1])

        self.conv0_4 = VGGBlock(nb_filter[0]*4+nb_filter[1], nb_filter[0], nb_filter[0])

        self.final = nn.Conv2d(nb_filter[0], num_classes, kernel_size=1)


    def forward(self, input):
        x0_0 = self.conv0_0(input)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], 1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], 1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))

        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], 1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))

        x4_0 = self.conv4_0(self.pool(x3_0))

        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], 1))

        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], 1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))      
        output = self.final(x0_4)
        return output


# ==============================================================================
# GigaTIME-Flash Architecture
# ==============================================================================

from timm.layers import SwiGLUPacked
try:
    from timm.models.vision_transformer import _create_vision_transformer
except ImportError:
    _create_vision_transformer = None
from timm.models.vision_transformer import VisionTransformer


CHANNEL_NAMES = [
    "DAPI", "TRITC", "Cy5", "PD-1_1:200", "CD14", "CD4", "T-bet", "CD34",
    "CD68_1:100", "CD16", "CD11c", "CD138", "CD20", "CD3_1:1000", "CD8",
    "PD-L1", "CK_1:150", "Ki67_1:150", "Tryptase", "Actin-D", "Caspase3-D",
    "PHH3-B", "Transgelin",
]
BACKGROUND_CHANNELS = {"TRITC", "Cy5"}
KEEP_CHANNEL_INDICES = [i for i, name in enumerate(CHANNEL_NAMES) if name not in BACKGROUND_CHANNELS]
PROTEIN_CHANNEL_NAMES = [CHANNEL_NAMES[i] for i in KEEP_CHANNEL_INDICES]


class LoraConfig:
    def __init__(self, r=8, lora_alpha=16, lora_dropout=0.1, target_modules=None):
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules or []


class LoRALinear(nn.Module):
    def __init__(self, base_layer, config):
        super().__init__()
        self.base_layer = base_layer
        self.scaling = {"default": config.lora_alpha / config.r}
        self.lora_dropout = nn.ModuleDict({"default": nn.Dropout(config.lora_dropout)})
        self.lora_A = nn.ModuleDict({"default": nn.Linear(base_layer.in_features, config.r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(config.r, base_layer.out_features, bias=False)})

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, x):
        result = self.base_layer(x)
        update = self.lora_B["default"](self.lora_A["default"](self.lora_dropout["default"](x)))
        return result + update * self.scaling["default"]


class BaseModelWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model


class PeftFallbackModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.base_model = BaseModelWrapper(model)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model.model, name)

    def forward(self, *args, **kwargs):
        return self.base_model.model(*args, **kwargs)


def apply_lora(module, config):
    for child_name, child in list(module.named_children()):
        if child_name in config.target_modules and isinstance(child, nn.Linear):
            setattr(module, child_name, LoRALinear(child, config))
        else:
            apply_lora(child, config)


def make_vit_small_patch16_dinov2():
    model_args = dict(
        patch_size=16, embed_dim=384, depth=12, num_heads=6, init_values=1e-5,
        mlp_ratio=2.66667 * 2, mlp_layer=SwiGLUPacked, act_layer=nn.SiLU, img_size=224,
    )
    if _create_vision_transformer is not None:
        try:
            return _create_vision_transformer("vit_small_patch14_dinov2", pretrained=False, **model_args)
        except Exception:
            pass
    return VisionTransformer(**model_args)


class GigaTIMEFlash(nn.Module):
    def __init__(self, num_classes=23):
        super().__init__()
        vit_encoder = make_vit_small_patch16_dinov2()
        config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["qkv", "proj"])
        apply_lora(vit_encoder, config)
        self.encoder = PeftFallbackModel(vit_encoder)
        self.num_classes = num_classes

        self.decoder4 = self._decoder_block(384, 192)
        self.decoder3 = self._decoder_block(192, 96)
        self.decoder2 = self._decoder_block(96, 48)
        self.decoder1 = self._decoder_block(48, 24)

        self.skip1 = self._skip_block(384, 48, 3)
        self.skip2 = self._skip_block(384, 96, 2)
        self.skip3 = self._skip_block(384, 192, 1)
        self.final_conv = nn.Conv2d(24, num_classes, kernel_size=1)

        self.encoder.patch_embed.img_size = (256, 256)
        self.encoder.patch_embed.grid_size = (16, 16)
        self.encoder.patch_embed.num_patches = 256

    @staticmethod
    def _decoder_block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
        )

    @staticmethod
    def _skip_block(in_channels, out_channels, times):
        layers = []
        for _ in range(times):
            layers.append(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2))
            in_channels = out_channels
        return nn.Sequential(*layers)

    @staticmethod
    def _tokens_to_patch(x):
        batch_size, num_tokens, channels = x.shape
        grid = int(num_tokens ** 0.5)
        return x.permute(0, 2, 1).contiguous().view(batch_size, channels, grid, grid)

    @staticmethod
    def _resize_pos_embed(pos_embed, new_grid_size):
        cls_tok, grid_tok = pos_embed[:, :1], pos_embed[:, 1:]
        old_num = int(grid_tok.shape[1] ** 0.5)
        grid_tok = grid_tok.reshape(1, old_num, old_num, -1).permute(0, 3, 1, 2)
        grid_tok = torch.nn.functional.interpolate(grid_tok, size=new_grid_size, mode="bicubic", align_corners=False)
        grid_tok = grid_tok.permute(0, 2, 3, 1).reshape(1, new_grid_size[0] * new_grid_size[1], -1)
        return torch.cat((cls_tok, grid_tok), dim=1)

    def forward(self, x):
        enc_outs = []
        x = self.encoder.patch_embed(x)
        _, num_tokens, _ = x.shape
        grid = int(num_tokens ** 0.5)

        pos_emb = self._resize_pos_embed(self.encoder.pos_embed, (grid, grid))
        x = x + pos_emb[:, 1:]
        x = self.encoder.patch_drop(x)
        x = self.encoder.norm_pre(x)

        for idx, block in enumerate(self.encoder.blocks):
            x = block(x)
            if idx in {3, 5, 8, 11}:
                enc_outs.append(x)

        x = self.decoder4(self._tokens_to_patch(enc_outs[3]))
        x = self.decoder3(x + self.skip3(self._tokens_to_patch(enc_outs[2])))
        x = self.decoder2(x + self.skip2(self._tokens_to_patch(enc_outs[1])))
        x = self.decoder1(x + self.skip1(self._tokens_to_patch(enc_outs[0])))
        x = self.final_conv(x)

        if x.shape[-1] != 256:
            x = nn.functional.interpolate(x, size=(256, 256), mode="bilinear", align_corners=True)
        return x


def load_flash(weights_path, device="cuda" if torch.cuda.is_available() else "cpu"):
    model = GigaTIMEFlash(num_classes=len(CHANNEL_NAMES))
    ckpt = torch.load(weights_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    ms = model.state_dict()
    loaded = {}
    for k, v in ckpt.items():
        cands = [k]
        if k.startswith("module."):
            cands.append(k[len("module."):])
        if ".base_layer." in k:
            cands.append(k.replace(".base_layer.", "."))
        if k.startswith("encoder.") and not k.startswith("encoder.base_model.model."):
            cands.append(k.replace("encoder.", "encoder.base_model.model.", 1))
        for c in cands:
            if c in ms and ms[c].shape == v.shape:
                loaded[c] = v
                break
    model.load_state_dict(loaded, strict=False)
    model.to(device)
    model.eval()
    return model