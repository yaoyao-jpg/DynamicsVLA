from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss

try:
    from transformers import Qwen2_5_VLForConditionalGeneration as HFQwen2_5_VLForConditionalGeneration
    from transformers.cache_utils import Cache
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLCausalLMOutputWithPast
except ImportError as exc:
    raise ImportError(
        "The installed transformers package must provide Qwen2.5-VL support. "
        "Please use a transformers build that includes Qwen2_5_VLForConditionalGeneration."
    ) from exc


class Qwen2_5_VLForConditionalGeneration(HFQwen2_5_VLForConditionalGeneration):
    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)

        self.bev_query_id = 0
        self.bev_loss_weight = 1
        self.bev_hidden_size = 1024
        self.bev_mid_channels = 256
        self.bev_h = 8
        self.bev_w = 16
        self.bev_num_classes = 7
        self.bev_llm_proj = nn.Linear(config.text_config.hidden_size, self.bev_hidden_size)

        def _make_block():
            return nn.Sequential(
                nn.Conv2d(self.bev_mid_channels, self.bev_mid_channels, kernel_size=3, padding=1),
                nn.GroupNorm(32, self.bev_mid_channels),
                nn.ReLU(inplace=True),
            )

        self.bev_block_8_16 = _make_block()
        self.bev_block_16_32 = _make_block()
        self.bev_block_32_64 = _make_block()
        self.bev_block_64_128 = _make_block()
        self.bev_block_128_256 = _make_block()
        self.bev_proj = nn.Conv2d(self.bev_hidden_size, self.bev_mid_channels, kernel_size=1)
        self.proj_bn = nn.GroupNorm(32, self.bev_mid_channels)
        self.proj_act = nn.ReLU(inplace=True)
        self.bev_cls = nn.Conv2d(self.bev_mid_channels, self.bev_num_classes, kernel_size=1)

        self.lat_query_id = 0
        self.lat_loss_weight = 1
        self.lat_head = nn.Linear(config.text_config.hidden_size, 128, bias=False)
        self.is_train = True

        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        second_per_grid_ts: Optional[torch.Tensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        bev_maps: Optional[torch.LongTensor] = None,
        lat_token: Optional[torch.LongTensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> Union[tuple, Qwen2_5_VLCausalLMOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs[0]
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.text_config.vocab_size,
                **kwargs,
            )

        bev_loss = None
        lat_loss = None
        if bev_maps is not None:
            bsz = input_ids.shape[0]
            bev_mask = input_ids.eq(self.bev_query_id)
            lat_mask = input_ids.eq(self.lat_query_id)
            assert bev_mask.any() and lat_mask.any(), "No <bev_query> or <lat_query> found in input_ids"

            bev_hidden = hidden_states[bev_mask].view(bsz, 128, hidden_states.size(-1))
            lat_hidden = hidden_states[lat_mask].view(bsz, 32, hidden_states.size(-1))

            bev_hidden_1024 = self.bev_llm_proj(bev_hidden)
            bev_x = bev_hidden_1024.permute(0, 2, 1).contiguous()
            bev_x = bev_x.view(bsz, 1024, self.bev_h, self.bev_w)

            bev_x = self.bev_proj(bev_x)
            bev_x = self.proj_bn(bev_x)
            bev_x = self.proj_act(bev_x)

            bev_x = self.bev_block_8_16(bev_x)
            bev_x = F.interpolate(bev_x, size=(16, 32), mode="bilinear", align_corners=False)
            bev_x = self.bev_block_16_32(bev_x)
            bev_x = F.interpolate(bev_x, size=(32, 64), mode="bilinear", align_corners=False)
            bev_x = self.bev_block_32_64(bev_x)
            bev_x = F.interpolate(bev_x, size=(64, 128), mode="bilinear", align_corners=False)
            bev_x = self.bev_block_64_128(bev_x)
            bev_x = F.interpolate(bev_x, size=(128, 256), mode="bilinear", align_corners=False)
            bev_x = self.bev_block_128_256(bev_x)

            bev_logits = self.bev_cls(bev_x)
            bev_loss = F.cross_entropy(bev_logits, bev_maps)

            lat_logits = self.lat_head(lat_hidden).float()
            lat_loss_fct = CrossEntropyLoss()
            lat_loss = lat_loss_fct(lat_logits.view(-1, 128), lat_token.view(-1).to(lat_logits.device))

            self._last_logs = {
                "action_loss": float(loss.detach().cpu()) if loss is not None else 0.0,
                "bev_loss": float(self.bev_loss_weight * bev_loss.detach().cpu()),
                "lat_loss": float(self.lat_loss_weight * lat_loss.detach().cpu()),
            }

            loss = (loss if loss is not None else 0) + self.bev_loss_weight * bev_loss + self.lat_loss_weight * lat_loss

        output = Qwen2_5_VLCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
        )
        return output if return_dict else output.to_tuple()


__all__ = ["Qwen2_5_VLForConditionalGeneration"]
