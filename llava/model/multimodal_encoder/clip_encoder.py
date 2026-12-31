import torch
import torch.nn as nn

from transformers import CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig

import sys
import os


class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        self.is_loaded = False

        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')

        if not delay_load:
            self.load_model()
        elif getattr(args, 'unfreeze_mm_vision_tower', False):
            self.load_model()
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        self.vision_tower.requires_grad_(False)

        self.is_loaded = True

    def feature_select(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer] # [1, 577, 1024]
        image_attentions = image_forward_outs.attentions # [1, 16, 577, 577]
        if self.select_feature == 'patch':
            image_features = image_features[:, 1:]
            image_attentions = torch.stack(image_attentions, dim=0) # [1, 16, 577, 577]
            image_attentions = image_attentions[:, :, :, 0, 1:] # [1, 16, 577]
            # image_attentions_x = image_attentions.unsqueeze(0) # [1, 16, 577, 577]
            # image_attentions_x = image_attentions_x[:, :, 0, :, 0, 1:].mean(dim=2)
            # if os.path.exists('attentions.pt'):
            #     # Load the attentions from the file
            #     image_attentions_all = torch.load('attentions.pt')
            #     image_attentions_all = torch.cat((image_attentions_all, image_attentions_x), dim=0)
            #     torch.save(image_attentions_all, 'attentions.pt')
            #     print(image_attentions_all.shape)
            # else:
            #     # Save the attentions to a file
            #     image_attentions_all = image_attentions_x
            #     torch.save(image_attentions_all, 'attentions.pt')
            #     print(image_attentions_all.shape)
        elif self.select_feature == 'cls_patch':
            image_features = image_features
            image_attentions = image_attentions
        else:
            raise ValueError(f'Unexpected select feature: {self.select_feature}')
        return image_features, image_attentions

    @anonymous.edu_grad()
    def forward(self, images):
        if type(images) is list:
            image_features, image_attentions = [], []
            for image in images:
                image_forward_out = self.vision_tower(image.to(device=self.device, dtype=self.dtype).unsqueeze(0), output_attentions=True, output_hidden_states=True)
                image_feature, image_attention = self.feature_select(image_forward_out)
                image_features.append(image_feature.to(image.dtype))
                image_attentions.append(image_attention.to(image.dtype))
        else:
            image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_attentions=True, output_hidden_states=True)
            image_features, image_attentions = self.feature_select(image_forward_outs)
            image_features, image_attentions = image_features.to(images.dtype), image_attentions.to(images.dtype)

        return image_features, image_attentions

    @anonymous.edu_grad()
    def forward_with_anchor(self, images, sim_layer_range=(16, 25)):
        """Single forward returning the three tensors the spatial-anchor stage needs.

        - patch_features:        hidden_states[select_layer][:, 1:]   (B, N, D_clip)
        - cls_attention:         attentions[select_layer][:, :, 0, 1:].sum(heads)  (B, N)
        - sim_hidden:            mean of hidden_states[s:e][:, 1:]    (B, N, D_clip)
                                 (used for the cosine-similarity factor of the affinity)
        """
        if isinstance(images, list):
            raise NotImplementedError("forward_with_anchor expects a stacked tensor input")

        out = self.vision_tower(
            images.to(device=self.device, dtype=self.dtype),
            output_attentions=True,
            output_hidden_states=True,
        )
        patch_features = out.hidden_states[self.select_layer][:, 1:]
        attn = out.attentions[self.select_layer]              # (B, H, N+1, N+1)
        cls_attention = attn[:, :, 0, 1:].sum(dim=1)          # (B, N)

        s, e = sim_layer_range
        if len(out.hidden_states) < e:
            raise ValueError(
                f"Vision encoder has {len(out.hidden_states)} hidden states; "
                f"similarity averages layers [{s}, {e})."
            )
        stacked = torch.stack(out.hidden_states[s:e], dim=0)  # (L, B, N+1, D)
        sim_hidden = stacked.mean(dim=0)[:, 1:]               # (B, N, D)

        return (
            patch_features.to(images.dtype),
            cls_attention.to(images.dtype),
            sim_hidden.to(images.dtype),
        )

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches_per_side(self):
        return self.config.image_size // self.config.patch_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2



class CLIPVisionTowerS2(CLIPVisionTower):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__(vision_tower, args, delay_load)

        self.s2_scales = getattr(args, 's2_scales', '336,672,1008')
        self.s2_scales = list(map(int, self.s2_scales.split(',')))
        self.s2_scales.sort()
        self.s2_split_size = self.s2_scales[0]
        self.s2_image_size = self.s2_scales[-1]

        try:
            from s2wrapper import forward as multiscale_forward
        except ImportError:
            raise ImportError('Package s2wrapper not found! Please install by running: \npip install git+https://github.com/bfshi/scaling_on_scales.git')
        self.multiscale_forward = multiscale_forward

        # change resize/crop size in preprocessing to the largest image size in s2_scale
        if not delay_load or getattr(args, 'unfreeze_mm_vision_tower', False):
            self.image_processor.size['shortest_edge'] = self.s2_image_size
            self.image_processor.crop_size['height'] = self.image_processor.crop_size['width'] = self.s2_image_size

    def load_model(self, device_map=None):
        if self.is_loaded:
            print('{} is already loaded, `load_model` called again, skipping.'.format(self.vision_tower_name))
            return

        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        self.vision_tower.requires_grad_(False)

        self.image_processor.size['shortest_edge'] = self.s2_image_size
        self.image_processor.crop_size['height'] = self.image_processor.crop_size['width'] = self.s2_image_size

        self.is_loaded = True

    @anonymous.edu_grad()
    def forward_feature(self, images):
        image_forward_outs = self.vision_tower(images.to(device=self.device, dtype=self.dtype), output_hidden_states=True)
        image_features = self.feature_select(image_forward_outs).to(images.dtype)
        return image_features

    @anonymous.edu_grad()
    def forward(self, images):
        if type(images) is list:
            image_features = []
            for image in images:
                image_feature = self.multiscale_forward(self.forward_feature, image.unsqueeze(0), img_sizes=self.s2_scales, max_split_size=self.s2_split_size)
                image_features.append(image_feature)
        else:
            image_features = self.multiscale_forward(self.forward_feature, images, img_sizes=self.s2_scales, max_split_size=self.s2_split_size)

        return image_features

    @property
    def hidden_size(self):
        return self.config.hidden_size * len(self.s2_scales)
