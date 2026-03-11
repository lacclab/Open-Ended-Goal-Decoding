import itertools
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlavaOnevisionConfig,
    LlavaOnevisionForConditionalGeneration,
    LlavaOnevisionImageProcessor,
    LlavaOnevisionProcessor,
)
from transformers.feature_extraction_utils import BatchFeature
from transformers.models.llava_onevision.modeling_llava_onevision import (
    LlavaOnevisionCausalLMOutputWithPast,
)
from transformers.models.llava_onevision.processing_llava_onevision import (
    LlavaOnevisionProcessorKwargs,
)

from src.configs.constants import MAX_SCANPATH_LENGTH, DataRepresentation, PredMode
from src.configs.data_args import DataArgs
from src.configs.data_path_args import DataPathArgs
from src.configs.model_args.model_specific_args.LlavaOneStopArgs import (
    LlavaOneStopArgs,
)
from src.configs.trainers import Base
from src.models.base_model import BaseModel

SYSTEM_MESSAGE_FOR_PARAGRAPH_ONLY_INPUT = """Task Description:
Your task is to generate a question a reader had in mind before reading a given paragraph. The input data is the paragraph itself in a standard textual format.

Input Format:
You will receive a paragraph in plain text format:

[Paragraph text]

Expected Output:
Generate the exact original question provided to the reader, accurately inferred from the paragraph content. Identify key themes, concepts, or statements in the paragraph that strongly indicate the question that initially motivated the reading.

Instructions:

Your output must precisely match the original question presented to the reader.

Focus specifically on central concepts, themes, or statements within the paragraph.

Produce only the exact original question as your output."""


@dataclass
class LlavaOutputWithPerTokenLoss:
    """
    Custom output class that includes per-token losses for monitoring.
    Extends the standard model output to include per-token loss information.
    """

    loss: Optional[torch.Tensor] = None
    logits: torch.Tensor = None
    per_token_losses: Optional[torch.Tensor] = None
    hidden_states: Optional[tuple] = None
    attentions: Optional[tuple] = None


@dataclass
class FixationsConfig:
    fixation_dim: int
    fixation_hidden_size: int
    dropout: float = 0.1


class LlavaOneStopProcessor(LlavaOnevisionProcessor):
    def _expand_image_tokens(
        self,
        text,
        image_sizes,
        special_token: str,
        num_frames: int = 1,
    ):
        prompt_strings = []
        for sample in text:
            while special_token in sample:
                image_size = next(image_sizes)
                num_image_tokens = image_size
                sample = sample.replace(
                    special_token, "<placeholder>" * num_image_tokens * num_frames, 1
                )
            prompt_strings.append(sample)
        text = [
            sample.replace("<placeholder>", special_token) for sample in prompt_strings
        ]
        return text

    def __call__(
        self,
        images=None,
        text=None,
        audio=None,
        **kwargs,
    ) -> BatchFeature:
        output_kwargs = self._merge_kwargs(
            LlavaOnevisionProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        if isinstance(text, str):
            text = [text]
        elif not isinstance(text, list) and not isinstance(text[0], str):
            raise ValueError(
                "Invalid input text. Please provide a string, or a list of strings"
            )

        image_inputs = {}

        if images is not None:
            image_inputs = self.image_processor(
                images, **output_kwargs["images_kwargs"]
            )

            image_sizes = iter(image_inputs["image_sizes"])
            text = self._expand_image_tokens(text, image_sizes, self.image_token)

        text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])
        return BatchFeature(data={**text_inputs, **image_inputs})


class LlavaOneStopImageProcessor(LlavaOnevisionImageProcessor):
    def __init__(self):
        super().__init__()

    def preprocess(
        self,
        images,  # fixations  # (batch_size, max_sequence_length, fixation_dim)
        do_resize: bool = None,
        size=None,
        image_grid_pinpoints=None,
        resample=None,
        do_rescale: bool = None,
        rescale_factor: float = None,
        do_normalize: bool = None,
        image_mean=None,
        image_std=None,
        do_pad=None,
        do_convert_rgb: bool = None,
        return_tensors=None,
        input_data_format=None,
    ):
        assert images.dim() == 2, (
            f"Invalid fixations shape: {images.shape}. Batched input is not supported."
        )
        return BatchFeature(
            data={
                "pixel_values": images,
                "image_sizes": [images.shape[0]],
            },
            tensor_type=return_tensors,
        )


class FixationsTower(nn.Module):
    def __init__(self, fixations_config: FixationsConfig):
        super().__init__()

        self.encoding_layers = nn.Sequential(
            nn.Linear(
                fixations_config.fixation_dim,
                fixations_config.fixation_hidden_size,
            ),
            nn.LeakyReLU(),
            nn.Dropout(fixations_config.dropout),
            nn.Linear(
                fixations_config.fixation_hidden_size,
                fixations_config.fixation_hidden_size,
            ),
            nn.LeakyReLU(),
            nn.Dropout(fixations_config.dropout),
            nn.Linear(
                fixations_config.fixation_hidden_size,
                fixations_config.fixation_hidden_size,
            ),
            nn.LeakyReLU(),
        )

        self.conv_layers = nn.Sequential(
            nn.Conv1d(
                fixations_config.fixation_hidden_size,
                fixations_config.fixation_hidden_size,
                kernel_size=3,
                padding=1,
            ),
            nn.LeakyReLU(),
            nn.Dropout(fixations_config.dropout),
            nn.Conv1d(
                fixations_config.fixation_hidden_size,
                fixations_config.fixation_hidden_size,
                kernel_size=3,
                padding=1,
            ),
            nn.LeakyReLU(),
            nn.Dropout(fixations_config.dropout),
            nn.Conv1d(
                fixations_config.fixation_hidden_size,
                fixations_config.fixation_hidden_size,
                kernel_size=3,
                padding=1,
            ),
            nn.LeakyReLU(),
        )

        self.final_layers = nn.Sequential(
            nn.Linear(
                fixations_config.fixation_hidden_size,
                fixations_config.fixation_hidden_size,
            ),
            nn.LeakyReLU(),
            nn.Linear(
                fixations_config.fixation_hidden_size,
                fixations_config.fixation_hidden_size,
            ),
        )

    def forward(self, fixations: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fixations (`torch.FloatTensor` of shape `(batch_size, max_sequence_length, fixation_dim)`):
                The tensors corresponding to the fixations features.

        Returns:
            `torch.FloatTensor` of shape `(batch_size, max_sequence_length, fixation_hidden_size)`:
                The processed fixations features.
        """
        assert fixations.dim() == 3 or fixations.dim() == 2, (
            f"Invalid fixations shape: {fixations.shape}"
        )
        squeeze_output = False
        if fixations.dim() == 2:
            fixations = fixations.unsqueeze(0)
            squeeze_output = True

        fixations = self.encoding_layers(fixations)

        # [batch_size, max_sequence_length, fixation_dim]
        fixations = fixations.transpose(
            1, 2
        )  # [batch_size, fixation_dim, max_sequence_length]
        fixations = self.conv_layers(fixations)
        fixations = fixations.transpose(
            1, 2
        )  # [batch_size, max_sequence_length, fixation_hidden_size]

        fixations = self.final_layers(fixations)

        if squeeze_output:
            fixations = fixations.squeeze(0)

        return fixations


class InnerLlavaOnevisionForConditionalGeneration(
    LlavaOnevisionForConditionalGeneration
):
    def __init__(self, llava_config: LlavaOnevisionConfig, fixations_config):
        super().__init__(llava_config)

        self.vision_tower = FixationsTower(fixations_config)

        self.multi_modal_projector = nn.Sequential(
            nn.Linear(
                fixations_config.fixation_hidden_size,
                llava_config.text_config.hidden_size,
            ),
            nn.GELU(),
            nn.Linear(
                llava_config.text_config.hidden_size,
                llava_config.text_config.hidden_size,
            ),
            nn.GELU(),
            nn.Linear(
                llava_config.text_config.hidden_size,
                llava_config.text_config.hidden_size,
            ),
        )

        self.vocab_size = llava_config.text_config.vocab_size
        self.language_model = AutoModelForCausalLM.from_pretrained(
            llava_config.text_config.name_or_path,
        )
        self.lora_applied = False
        self.post_init()

    def _get_inputs_embeds(self, processor, prompt, fixation_features, scanpath):
        # get fixations features
        if fixation_features.shape[0] > 0:  # if there are fixations
            fixation_features = self.get_fixations_features(fixation_features)
            fixations_position_ids = scanpath.unsqueeze(
                0
            )  # will need to be shifted +(position of first token in the paragraph)
        else:
            fixations_position_ids = torch.zeros(0, 0).to(scanpath.device)
        inputs = processor(
            text=prompt,
            images=fixation_features,
            return_tensors="pt",
        )  # keys: input_ids, pixel_values, image_sizes, attention_mask

        inputs.input_ids = inputs.input_ids.to(self.language_model.device)
        inputs.attention_mask = inputs.attention_mask.to(self.language_model.device)
        inputs.pixel_values = inputs.pixel_values.to(self.language_model.device)
        inputs.image_sizes = inputs.image_sizes.to(self.language_model.device)

        position_ids = torch.arange(
            inputs.input_ids.shape[1], device=inputs.input_ids.device
        )
        position_ids = position_ids.unsqueeze(0).expand(inputs.input_ids.shape)

        if (
            fixation_features.shape[0] > 0
        ):  # if there are fixations, need to find the position of the image tokens and replace with fixation features
            # find position of first token in the paragraph
            # inputs.input_ids is shaped (batch_size, max_sequence_length) === (1, max_sequence_length)
            conversation_lines = split_list_by_value(
                inputs.input_ids.squeeze(0), 510
            )  # split by ':\n' token
            paragraph_line_idx = 2  # paragraph is the 4th line
            first_paragraph_token_idx = (
                sum(len(line) for line in conversation_lines[:paragraph_line_idx])
                + paragraph_line_idx
            )  # sum of lengths of lines before the paragraph + number of ":\n" tokens deleted due to split

            fixations_position_ids += first_paragraph_token_idx

        image_token_id = processor.tokenizer.encode(processor.image_token)[0]
        image_token_positions = [
            i for i, x in enumerate(inputs.input_ids[0]) if x == image_token_id
        ]

        # create embeddings
        inputs_embeds = self.language_model.get_input_embeddings()(inputs.input_ids)
        # replace embeddings of image tokens with fixations features
        assert len(image_token_positions) == fixations_position_ids.shape[1], (
            f"Number of image tokens ({len(image_token_positions)}) does not match the number of fixations  ({fixations_position_ids.shape[1]})"
        )
        inputs_embeds[0, image_token_positions] = fixation_features.to(
            inputs_embeds.dtype
        )
        # replace position ids of image tokens with fixations position ids
        position_ids[0, image_token_positions] = fixations_position_ids

        return inputs_embeds, position_ids

    def forward(
        self,
        # --- Input option 1 ---
        prompt: str,
        fixation_features: torch.Tensor = None,
        scanpath: torch.Tensor = None,
        processor: LlavaOneStopProcessor = None,
        # --- Input option 2 ---
        inputs_embeds: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        # --- Should be here
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        # ---
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,  # Not in use
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
    ) -> Union[
        Tuple, LlavaOnevisionCausalLMOutputWithPast, LlavaOutputWithPerTokenLoss
    ]:
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        if inputs_embeds is None:
            inputs_embeds, position_ids = self._get_inputs_embeds(
                processor=processor,
                prompt=prompt,
                fixation_features=fixation_features,
                scanpath=scanpath,
            )

        outputs = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
            num_logits_to_keep=num_logits_to_keep,
        )

        logits = outputs[0]

        loss = None
        per_token_losses = None
        if labels is not None:
            # Shift so that tokens < n predict n
            if attention_mask is not None:
                # we use the input attention mask to shift the logits and labels, because it is 2D.
                # we also crop attn mask in case it is longer, which happens in PrefixTuning with peft
                shift_attention_mask = attention_mask[:, -(logits.shape[1] - 1) :].to(
                    logits.device
                )
                shift_logits = logits[..., :-1, :][
                    shift_attention_mask.to(logits.device) != 0
                ].contiguous()
                shift_labels = labels[..., 1:][
                    shift_attention_mask.to(labels.device) != 0
                ].contiguous()
            else:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            # Compute both scalar loss (for training) and per-token loss (for monitoring)
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1).to(shift_logits.device),
            )

            # Also compute per-token losses (for monitoring and debugging)
            loss_fct_per_token = nn.CrossEntropyLoss(
                ignore_index=-100, reduction="none"
            )
            per_token_losses = loss_fct_per_token(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1).to(shift_logits.device),
            )

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return LlavaOutputWithPerTokenLoss(
            loss=loss,
            logits=logits,
            per_token_losses=per_token_losses,
            hidden_states=outputs.hidden_states
            if hasattr(outputs, "hidden_states")
            else None,
            attentions=outputs.attentions if hasattr(outputs, "attentions") else None,
        )

    def get_fixations_features(
        self,
        pixel_values: torch.Tensor,
    ):
        image_features = self.vision_tower(
            pixel_values
        )  # (batch_size, max_sequence_length, fixation_hidden_size)
        image_features = self.multi_modal_projector(
            image_features
        )  # (batch_size, max_sequence_length, hidden_size)

        return image_features


class LlavaOneStopModel(BaseModel):
    def __init__(
        self,
        model_args: LlavaOneStopArgs,
        trainer_args: Base,
        data_args: DataArgs,
        data_path_args: DataPathArgs,
    ):
        super().__init__(model_args, trainer_args)
        print(f"Is training: {model_args.is_training}")

        self.model_args = model_args
        self.model_params = model_args.model_params

        self.prediction_mode = model_args.prediction_config.prediction_mode
        self.concat_or_duplicate = model_args.model_params.concat_or_duplicate

        self.llava_config = LlavaOnevisionConfig.from_pretrained(
            model_args.model_params.llava_config_path
        )
        self.fixations_config = FixationsConfig(
            fixation_dim=model_args.fixation_dim,
            fixation_hidden_size=model_args.model_params.fixations_hidden_size,
            dropout=model_args.model_params.fixations_tower_dropout,
        )

        self.text_dataset_tokenizer = AutoTokenizer.from_pretrained(model_args.backbone)
        self.processor = LlavaOneStopProcessor.from_pretrained(
            model_args.model_params.llava_config_path
        )
        self.processor.image_processor = LlavaOneStopImageProcessor()

        self.model = InnerLlavaOnevisionForConditionalGeneration(
            self.llava_config,
            self.fixations_config,
        )

        # freeze language model if specified in the config
        if model_args.freeze_lm:
            for param in self.model.language_model.parameters():
                param.requires_grad = False

        # Apply LoRA adapters for parameter-efficient fine-tuning
        if model_args.freeze_lm:  # Only apply LoRA if LM is frozen
            from peft import LoraConfig, get_peft_model

            print("Applying LoRA adapters to frozen language model...")
            lora_config = LoraConfig(
                task_type="CAUSAL_LM",
                inference_mode=False,
                r=16,  # Rank - good balance for fast experiments
                lora_alpha=32,  # Typically 2x rank
                lora_dropout=0.1,
                target_modules=[
                    # Attention layers
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    # MLP layers
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            )
            self.model.language_model = get_peft_model(
                self.model.language_model, lora_config
            )
            print(f"✓ LoRA adapters applied successfully (r={lora_config.r})")

            # Print trainable parameters for verification
            trainable = sum(
                p.numel() for p in self.model.parameters() if p.requires_grad
            )
            total = sum(p.numel() for p in self.model.parameters())
            print(
                f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)"
            )

        # Compile model with torch.compile for performance speedup
        if model_args.use_torch_compile:
            print("Compiling model with torch.compile()...")
            self.model.language_model = torch.compile(
                self.model.language_model,
                mode="default",  # Balanced optimization without CUDA graphs
                fullgraph=False,  # Handle dynamic shapes
            )
            print("✓ Language model compiled successfully")

        self.save_hyperparameters()

    def prepare_question_generation_input(
        self,
        question_ids,
        question_masks,
        fixation_features,
        scanpath,
        paragraph_input_ids,
        paragraph_input_masks,
    ):
        """
        Input:
            question_ids: (num_qs, max_q_len)
            question_masks: (num_qs, max_q_len)
            fixation_features: (max_f_length, fixation_dim)
            scanpath: (max_f_length)
            paragraph_input_ids: (max_p_len)
            paragraph_input_masks: (max_p_len)

        Output:
            List of Dictionaries with keys:
                "fixation_features": (trimmed_f_length, fixation_dim)
                "scanpath": (trimmed_f_length)
                "prompt": str
                "labels": (total_tokens)

        """
        num_questions = question_ids.shape[0]

        # trim paragraph
        paragraph_input_ids, paragraph_input_masks = self.trim_sequence(
            paragraph_input_ids, paragraph_input_masks
        )
        paragraph_text = self.text_dataset_tokenizer.decode(
            paragraph_input_ids, skip_special_tokens=True
        )
        paragraph_text = paragraph_text.lstrip()

        fixation_features, scanpath = self.trim_sequence(
            fixation_features, scanpath, mask_value=-1
        )

        generation_inputs = []

        for i in range(num_questions):
            q_ids = question_ids[i, :]  # (max_q_len)
            q_masks = question_masks[i, :]  # (max_q_len)

            # trim question
            q_ids, q_masks = self.trim_sequence(q_ids, q_masks)

            # decode to text
            question_text = self.text_dataset_tokenizer.decode(
                q_ids, skip_special_tokens=True
            )
            question_text = question_text.lstrip()
            if self.model_args.text_only:
                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": SYSTEM_MESSAGE_FOR_PARAGRAPH_ONLY_INPUT,
                            },
                            {"type": "text", "text": paragraph_text},
                        ],
                    },
                ]
                fixation_features = torch.zeros(0, 0).to(fixation_features.device)

            else:
                conversation = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Given the attached eye tracking data:",
                            },
                            {"type": "image"},
                            {
                                "type": "text",
                                "text": "The user read the following paragraph:",
                            },
                            {"type": "text", "text": paragraph_text},
                            {
                                "type": "text",
                                "text": "What question did the user read, before reading the paragraph, based on the eye tracking data?",
                            },
                        ],
                    },
                ]
            prompt = self.processor.apply_chat_template(
                conversation, add_generation_prompt=True
            )
            prompt += question_text
            prompt += self.processor.tokenizer.eos_token

            # create labels
            tokenized_prompt = self.processor.tokenizer.encode(prompt)
            split_by_newline = split_list_by_value(
                tokenized_prompt, 198
            )  # split by '\n' token
            len_of_question_tokens = len(split_by_newline[-1])
            labels = torch.zeros(
                len(tokenized_prompt)
                + fixation_features.shape[0]
                - 1 * (fixation_features.shape[0] > 0)
            ).fill_(
                -100
            )  # -100 is the ignore index. -1 for the placeholder token of the image
            labels[-len_of_question_tokens:] = torch.tensor(tokenized_prompt)[
                -len_of_question_tokens:
            ]
            labels = labels.unsqueeze(0)
            labels = labels.long()

            generation_inputs.append(
                {
                    "fixation_features": fixation_features,
                    "scanpath": scanpath,
                    "prompt": prompt,
                    "labels": labels,
                }
            )

        return generation_inputs

    def prepare_multiple_choice_input(
        self,
        input_ids,
        input_masks,
        fixation_features,
        scanpath,
    ):
        sep_positions = (
            (input_ids == self.text_dataset_tokenizer.sep_token_id)
            .nonzero(as_tuple=True)[0]
            .cpu()
            .numpy()
        )

        # Calculate the sizes of the splits
        split_sizes = np.diff(a=sep_positions, prepend=0, append=input_ids.size(dim=0))
        assert split_sizes.sum() == input_ids.size(dim=0), (
            f"split_sizes.sum(): {split_sizes.sum()}"
        )
        assert split_sizes.size == 4, (
            f"split_sizes.size: {split_sizes.size} but expected 4"
        )

        p_ids, _, q_ids, _ = torch.split(
            tensor=input_ids,
            split_size_or_sections=split_sizes.tolist(),
            dim=0,
        )

        # convert to text
        paragraph_text = self.text_dataset_tokenizer.decode(
            p_ids, skip_special_tokens=True
        )
        paragraph_text = paragraph_text.lstrip()
        question_text = self.text_dataset_tokenizer.decode(
            q_ids, skip_special_tokens=True
        )
        question_text = question_text.lstrip()

        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Given the attached eye tracking data:",
                    },
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": "The user read the following paragraph:",
                    },
                    {"type": "text", "text": paragraph_text},
                    {
                        "type": "text",
                        "text": "What question did the user read, before reading the paragraph, based on the eye tracking data?",
                    },
                ],
            },
        ]

        prompt = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True
        )
        prompt += question_text
        prompt += self.processor.tokenizer.eos_token

        # create labels
        tokenized_prompt = self.processor.tokenizer.encode(prompt)
        split_by_newline = split_list_by_value(
            tokenized_prompt, 198
        )  # split by '\n' token
        len_of_question_tokens = len(split_by_newline[-1])
        labels = torch.zeros(
            len(tokenized_prompt) + fixation_features.shape[0] - 1
        ).fill_(
            -100
        )  # -100 is the ignore index. -1 for the placeholder token of the image
        labels[-len_of_question_tokens:] = torch.tensor(tokenized_prompt)[
            -len_of_question_tokens:
        ]
        labels = labels.unsqueeze(0)
        labels = labels.long()

        multiple_choice_input = {
            "fixation_features": fixation_features,
            "scanpath": scanpath,
            "prompt": prompt,
            "labels": labels,
        }

        return multiple_choice_input

    def handle_concat_mode(self, batch_data):
        # for multiple choice the input_ids are of form:
        # <paragraph> [sep] [sep] The question the reader read is: <question>.
        multiple_choice_input = self.prepare_multiple_choice_input(
            input_ids=batch_data.input_ids,  # [max_sequence_length]
            input_masks=batch_data.input_masks,  # [max_sequence_length]
            fixation_features=batch_data.fixation_features,  # [max_f_length, fixation_dim]
            scanpath=batch_data.scanpath,  # [max_f_length]
        )

        output = self.model.forward(**multiple_choice_input, processor=self.processor)

        next_word_prediction_loss = output.loss  # ? .to(device)?

        return next_word_prediction_loss

    def handle_duplicate_mode(self, batch_data):
        generation_inputs = self.prepare_question_generation_input(
            question_ids=batch_data.question_ids,
            question_masks=batch_data.question_masks,
            fixation_features=batch_data.fixation_features,
            scanpath=batch_data.scanpath,
            paragraph_input_ids=batch_data.paragraph_input_ids,
            paragraph_input_masks=batch_data.paragraph_input_masks,
        )  # List of Dictionaries, each with keys: "fixation_features", "scanpath", "prompt", "labels"
        if self.model_args.optimize_for_true_question_only:
            labels = batch_data.labels.unsqueeze(dim=0).to(self.device)
            output = self.model.forward(
                **generation_inputs[labels.squeeze().item()], processor=self.processor
            )

            # Monitor per-token losses for debugging (5% of samples during training)
            if self.training and torch.rand(1).item() < 0.01:
                if (
                    hasattr(output, "per_token_losses")
                    and output.per_token_losses is not None
                ):
                    per_token_losses = output.per_token_losses
                    non_zero_mask = per_token_losses > 0  # Ignore masked positions

                    if non_zero_mask.any():
                        non_zero_losses = per_token_losses[non_zero_mask]
                        true_question_idx = labels.squeeze().item()

                        print(
                            f"\n=== Per-Token Loss Analysis (True Question {true_question_idx}) ==="
                        )
                        print(f"Scalar loss: {output.loss.item():.4f}")
                        print(
                            f"Mean per-token loss: {non_zero_losses.mean().item():.4f}"
                        )
                        print(f"Max per-token loss: {non_zero_losses.max().item():.4f}")
                        print(f"Min per-token loss: {non_zero_losses.min().item():.4f}")
                        print(f"Num tokens: {non_zero_mask.sum().item()}")

                        # Decode the hardest tokens (need to extract from labels)
                        gen_input = generation_inputs[true_question_idx]
                        label_tensor = gen_input["labels"]
                        shift_label_ids = label_tensor[..., 1:].reshape(-1)

                        # plot the actual question
                        question_token_ids = shift_label_ids[
                            shift_label_ids != -100
                        ]  # filter out -100
                        question_text = self.processor.tokenizer.decode(
                            question_token_ids.cpu().numpy()
                        )
                        print(f"\nActual question text: {question_text}")

                        # Show top-5 hardest tokens
                        top_k = min(5, len(non_zero_losses))
                        top_losses, top_indices = torch.topk(non_zero_losses, top_k)

                        # Show top-5 easiest tokens as well for contrast
                        bottom_k = min(5, len(non_zero_losses))
                        bottom_losses, bottom_indices = torch.topk(
                            non_zero_losses, bottom_k, largest=False
                        )

                        # Get the actual token indices in the full sequence
                        actual_indices = torch.nonzero(non_zero_mask).squeeze()
                        if actual_indices.dim() == 0:
                            actual_indices = actual_indices.unsqueeze(0)
                        actual_indices = actual_indices[top_indices]

                        # Get the actual token indices for the easiest tokens
                        bottom_actual_indices = torch.nonzero(non_zero_mask).squeeze()
                        if bottom_actual_indices.dim() == 0:
                            bottom_actual_indices = bottom_actual_indices.unsqueeze(0)
                        bottom_actual_indices = bottom_actual_indices[bottom_indices]

                        # Map back to question token positions
                        if len(actual_indices) <= len(shift_label_ids):
                            hardest_token_ids = shift_label_ids[
                                actual_indices.to(shift_label_ids.device)
                            ]
                            easiest_token_ids = shift_label_ids[
                                bottom_actual_indices.to(shift_label_ids.device)
                            ]

                            print(f"Top-{top_k} hardest tokens:")
                            for idx, (loss_val, token_id) in enumerate(
                                zip(top_losses, hardest_token_ids)
                            ):
                                token_text = self.processor.tokenizer.decode(
                                    [token_id.item()]
                                )
                                print(
                                    f"  {idx + 1}. Token '{token_text}' (id={token_id.item()}): loss={loss_val.item():.4f}"
                                )

                            print(f"\nTop-{bottom_k} easiest tokens:")
                            for idx, (loss_val, token_id) in enumerate(
                                zip(bottom_losses, easiest_token_ids)
                            ):
                                token_text = self.processor.tokenizer.decode(
                                    [token_id.item()]
                                )
                                print(
                                    f"  {idx + 1}. Token '{token_text}' (id={token_id.item()}): loss={loss_val.item():.4f}"
                                )

            return labels, output.loss.unsqueeze(0)
        else:
            outputs = []
            num_dups = len(generation_inputs)
            for i in range(num_dups):
                outputs.append(
                    self.model.forward(**generation_inputs[i], processor=self.processor)
                )

            device = outputs[0].loss.device
            labels = batch_data.labels.unsqueeze(dim=0).to(device)
            true_question_idx = labels.squeeze().item()

            # Monitor per-token losses for debugging (5% of samples during training, only for true question)
            if self.training and torch.rand(1).item() < 0.05:
                output = outputs[true_question_idx]
                if (
                    hasattr(output, "per_token_losses")
                    and output.per_token_losses is not None
                ):
                    per_token_losses = output.per_token_losses
                    non_zero_mask = per_token_losses > 0  # Ignore masked positions

                    if non_zero_mask.any():
                        non_zero_losses = per_token_losses[non_zero_mask]

                        print(
                            f"\n=== Per-Token Loss Analysis (True Question {true_question_idx}) ==="
                        )
                        print(f"Scalar loss: {output.loss.item():.4f}")
                        print(
                            f"Mean per-token loss: {non_zero_losses.mean().item():.4f}"
                        )
                        print(f"Max per-token loss: {non_zero_losses.max().item():.4f}")
                        print(f"Min per-token loss: {non_zero_losses.min().item():.4f}")
                        print(f"Num tokens: {non_zero_mask.sum().item()}")
                        # Decode the hardest tokens (need to extract from labels)
                        gen_input = generation_inputs[true_question_idx]
                        label_tensor = gen_input["labels"]
                        shift_label_ids = label_tensor[..., 1:].reshape(-1)

                        # plot the actual question
                        question_token_ids = shift_label_ids[
                            shift_label_ids != -100
                        ]  # filter out -100
                        question_text = self.processor.tokenizer.decode(
                            question_token_ids.cpu().numpy()
                        )
                        print(f"\nActual question text: {question_text}")

                        # Show top-5 hardest tokens
                        top_k = min(5, len(non_zero_losses))
                        top_losses, top_indices = torch.topk(non_zero_losses, top_k)

                        # Get the actual token indices in the full sequence
                        actual_indices = torch.nonzero(non_zero_mask).squeeze()
                        if actual_indices.dim() == 0:
                            actual_indices = actual_indices.unsqueeze(0)
                        actual_indices = actual_indices[top_indices]

                        # Map back to question token positions
                        if len(actual_indices) <= len(shift_label_ids):
                            hardest_token_ids = shift_label_ids[
                                actual_indices.to(shift_label_ids.device)
                            ]

                            print(f"Top-{top_k} hardest tokens:")
                            for idx, (loss_val, token_id) in enumerate(
                                zip(top_losses, hardest_token_ids)
                            ):
                                token_text = self.processor.tokenizer.decode(
                                    [token_id.item()]
                                )
                                print(
                                    f"  {idx + 1}. Token '{token_text}' (id={token_id.item()}): loss={loss_val.item():.4f}"
                                )

            # predictions - predict the question with the lowest mean CE loss
            # Use -loss (mean log-prob per token) as the logit — length-neutral.
            # argmax(-loss) = argmin(loss), same ranking as 1/loss but without the
            # squashing effect that compressed softmax probabilities to near-uniform.
            logits = (
                torch.stack([-output.loss for output in outputs])
                .to(device)
                .unsqueeze(0)
            )  # higher (less negative) = lower mean CE = more likely question

            return labels, logits

    def shared_step(self, batch):
        batch_data = self.unpack_batch(batch)

        # assert bs is 1
        assert batch_data.fixation_features.shape[0] == 1, "Batch size must be 1"

        # remove batch dimension
        batch_data.fixation_features = batch_data.fixation_features.squeeze(0)
        batch_data.scanpath = batch_data.scanpath.squeeze(0)
        batch_data.question_ids = batch_data.question_ids.squeeze(0)
        batch_data.question_masks = batch_data.question_masks.squeeze(0)
        batch_data.paragraph_input_ids = batch_data.paragraph_input_ids.squeeze(0)
        batch_data.paragraph_input_masks = batch_data.paragraph_input_masks.squeeze(0)
        batch_data.labels = batch_data.labels.squeeze(0)
        batch_data.input_ids = batch_data.input_ids.squeeze(0)
        batch_data.input_masks = batch_data.input_masks.squeeze(0)

        if self.concat_or_duplicate == DataRepresentation.DUPLICATE:
            batch_data.fixation_features = batch_data.fixation_features[0, ...]
            batch_data.scanpath = batch_data.scanpath[0, ...]

        # Shapes:
        # labels: int
        # paragraph_input_ids: (max_p_len)
        # paragraph_input_masks: (max_p_len)
        # fixation_features: (max_f_length, fixation_dim)
        # scanpath: (max_f_length)
        # question_ids: (num_qs, max_q_len)
        # question_masks: (num_qs, max_q_len)

        match self.concat_or_duplicate:
            case DataRepresentation.CONCAT:
                next_word_prediction_loss = self.handle_concat_mode(batch_data)
                loss = next_word_prediction_loss
                device = loss.device
                labels = batch_data.labels.unsqueeze(dim=0).to(device)
                logits = torch.zeros(
                    (len(labels), self.num_classes), device=device, dtype=loss.dtype
                )  #! batch_size = 1
                logits[..., labels] = 1  # one-hot encoding

                ordered_labels, ordered_logits = labels, logits

            case DataRepresentation.DUPLICATE:
                labels, logits = self.handle_duplicate_mode(batch_data)
                if self.prediction_mode in (PredMode.QUESTION_LABEL,):
                    if self.model_args.optimize_for_true_question_only:
                        # if optimize_for_true_question_only is True,
                        # we return the loss of the true question as the "logits", and the labels are the same as the input labels (the index of the true question).
                        loss = logits
                        # create dummy logits where the "logit" of the true question is 1 and the rest are 0, for the purpose of evaluation metrics that expect logits
                        device = loss.device
                        logits = torch.zeros(
                            (len(labels), self.num_classes),
                            device=device,
                            dtype=loss.dtype,
                        )  #! batch_size = 1
                        logits[..., labels] = 1  # one-hot encoding
                    else:
                        loss = self.loss(logits, labels)
                else:
                    raise NotImplementedError(
                        f"Prediction mode {self.prediction_mode} not implemented"
                    )
                ordered_labels, ordered_logits = self.order_labels_logits(
                    logits=logits,
                    labels=labels,
                    answer_mapping=batch_data.answer_mappings,
                )
            case _:
                raise NotImplementedError(
                    f"Data representation {self.concat_or_duplicate} not implemented"
                )

        return (
            ordered_labels,
            loss,
            ordered_logits,
            labels,
            logits,
        )

    def prepare_generation_input(
        self,
        fixation_features,
        scanpath,
        paragraph_input_ids,
        paragraph_input_masks,
    ):
        # convert to text
        paragraph_text = self.text_dataset_tokenizer.decode(
            paragraph_input_ids, skip_special_tokens=True
        )
        paragraph_text = paragraph_text.lstrip()

        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Given the attached eye tracking data:",
                    },
                    {"type": "image"},
                    {
                        "type": "text",
                        "text": "The user read the following paragraph:",
                    },
                    {"type": "text", "text": paragraph_text},
                    {
                        "type": "text",
                        "text": "What question did the user read, before reading the paragraph, based on the eye tracking data?",
                    },
                ],
            },
        ]

        prompt = self.processor.apply_chat_template(
            conversation, add_generation_prompt=True
        )

        generation_input = {
            "fixation_features": fixation_features,
            "scanpath": scanpath,
            "prompt": prompt,
        }

        return generation_input

    def generate_step(
        self, batch, max_new_tokens=50, use_kv_cache=True
    ) -> Tuple[str, str]:
        """
        Generate text autoregressively from the model.

        Args:
            batch: Input batch data
            max_new_tokens: Maximum number of tokens to generate
            use_kv_cache: If True, use KV caching for faster generation (default: True)

        Returns:
            (generated_text, question_text)
        """
        # Wrap entire generation in inference mode for better performance
        with torch.inference_mode():
            batch_data = self.unpack_batch(batch)

            # assert bs is 1
            assert batch_data.fixation_features.shape[0] == 1, "Batch size must be 1"

            # remove batch dimension
            batch_data.fixation_features = batch_data.fixation_features.squeeze(0).to(
                self.device
            )
            batch_data.scanpath = batch_data.scanpath.squeeze(0).to(self.device)
            batch_data.question_ids = batch_data.question_ids.squeeze(0).to(self.device)
            batch_data.question_masks = batch_data.question_masks.squeeze(0).to(
                self.device
            )
            batch_data.paragraph_input_ids = batch_data.paragraph_input_ids.squeeze(
                0
            ).to(self.device)
            batch_data.paragraph_input_masks = batch_data.paragraph_input_masks.squeeze(
                0
            ).to(self.device)
            batch_data.labels = batch_data.labels.squeeze(0).to(self.device)
            batch_data.input_ids = batch_data.input_ids.squeeze(0).to(self.device)
            batch_data.input_masks = batch_data.input_masks.squeeze(0).to(self.device)

            if self.concat_or_duplicate == DataRepresentation.DUPLICATE:
                batch_data.fixation_features = batch_data.fixation_features[0, ...]
                batch_data.scanpath = batch_data.scanpath[0, ...]

            generation_inputs = self.prepare_generation_input(
                fixation_features=batch_data.fixation_features,
                scanpath=batch_data.scanpath,
                paragraph_input_ids=batch_data.paragraph_input_ids,
                paragraph_input_masks=batch_data.paragraph_input_masks,
            )

            inputs_embeds, position_ids = self.model._get_inputs_embeds(
                processor=self.processor,
                prompt=generation_inputs["prompt"],
                fixation_features=generation_inputs["fixation_features"],
                scanpath=generation_inputs["scanpath"],
            )

            # DEBUG: Print position_ids to understand the issue
            print("\n=== GENERATION DEBUG INFO ===")
            print(f"Prompt length (embeddings): {inputs_embeds.shape[1]}")
            print(f"Position IDs shape: {position_ids.shape}")
            print(f"Position IDs (first 50): {position_ids[0, :50].tolist()}")
            print(f"Position IDs (last 20): {position_ids[0, -20:].tolist()}")
            print(f"Max position ID: {position_ids.max().item()}")
            print(f"Scanpath (first 10): {generation_inputs['scanpath'][:10].tolist()}")

            # CRITICAL FIX: Track the actual sequential length of the prompt
            # The position_ids returned by _get_inputs_embeds have been modified
            # to place fixations at paragraph positions, creating non-sequential IDs.
            # For generation, we need to use the true sequential position.
            prompt_seq_length = inputs_embeds.shape[1]

            # Create attention mask for the prompt (all ones)
            attention_mask = torch.ones(
                (1, prompt_seq_length), dtype=torch.long, device=inputs_embeds.device
            )

            # Initialize KV cache
            past_key_values = None
            generated_tokens = []

            # Iteratively generate tokens
            current_embeds = inputs_embeds
            current_position_ids = position_ids
            current_attention_mask = attention_mask

            for step_idx in range(max_new_tokens):
                outputs = self.model.language_model(
                    inputs_embeds=current_embeds,
                    attention_mask=current_attention_mask,
                    position_ids=current_position_ids,
                    past_key_values=past_key_values if use_kv_cache else None,
                    use_cache=use_kv_cache,
                    return_dict=True,
                )

                logits = outputs.logits
                # Get logits for the last token
                logits = logits[0, -1, :]

                # Use argmax to get the most likely token
                predicted_token = logits.argmax()

                # DEBUG: Print first few generation steps
                if step_idx < 5:
                    decoded_processor = self.processor.tokenizer.decode(
                        [predicted_token.item()]
                    )
                    decoded_text_dataset = self.text_dataset_tokenizer.decode(
                        [predicted_token.item()]
                    )
                    print(
                        f"Step {step_idx}: position={current_position_ids[0, -1].item() if current_position_ids.shape[1] > 0 else 'N/A'}, token_id={predicted_token.item()}"
                    )
                    print(f"  Decoded (processor): '{decoded_processor}'")
                    print(f"  Decoded (text_dataset): '{decoded_text_dataset}'")

                # Stop if EOS token is generated
                # CRITICAL: Use processor tokenizer's EOS, not text_dataset_tokenizer
                if predicted_token == self.processor.tokenizer.eos_token_id:
                    print(f"EOS token generated at step {step_idx}")
                    break

                generated_tokens.append(predicted_token.item())

                # Prepare inputs for next iteration
                if use_kv_cache:
                    # With KV cache: only pass the new token embedding and position
                    # The cache contains all previous token information
                    past_key_values = outputs.past_key_values
                    current_embeds = self.model.language_model.get_input_embeddings()(
                        predicted_token.unsqueeze(0).unsqueeze(0)
                    )
                    # CRITICAL FIX: Use sequential position based on actual prompt length + generated tokens
                    # not based on the modified position_ids which have fixation positions
                    next_position = prompt_seq_length + step_idx
                    current_position_ids = torch.tensor(
                        [[next_position]],
                        device=current_position_ids.device,
                        dtype=current_position_ids.dtype,
                    )
                    # Extend attention mask
                    current_attention_mask = torch.cat(
                        [
                            current_attention_mask,
                            torch.ones(
                                (1, 1), dtype=torch.long, device=attention_mask.device
                            ),
                        ],
                        dim=1,
                    )
                else:
                    # Without KV cache: concatenate all tokens (original behavior)
                    new_token_embed = self.model.language_model.get_input_embeddings()(
                        predicted_token.unsqueeze(0).unsqueeze(0)
                    )
                    inputs_embeds = torch.cat([inputs_embeds, new_token_embed], dim=1)

                    # CRITICAL FIX: Use sequential positions
                    next_position = prompt_seq_length + step_idx
                    position_ids = torch.cat(
                        [
                            position_ids,
                            torch.tensor(
                                [[next_position]],
                                device=position_ids.device,
                                dtype=position_ids.dtype,
                            ),
                        ],
                        dim=1,
                    )
                    # Extend attention mask
                    attention_mask = torch.cat(
                        [
                            attention_mask,
                            torch.ones(
                                (1, 1), dtype=torch.long, device=attention_mask.device
                            ),
                        ],
                        dim=1,
                    )

                    current_embeds = inputs_embeds
                    current_position_ids = position_ids
                    current_attention_mask = attention_mask

            # Decode generated tokens with skip_special_tokens to get clean text
            # CRITICAL: Use processor tokenizer, not text_dataset_tokenizer!
            # The model generates token IDs from processor.tokenizer's vocabulary
            generated_text = self.processor.tokenizer.decode(
                generated_tokens, skip_special_tokens=True
            )
            # For the true question: it was tokenized with text_dataset_tokenizer during data loading
            question_text = self.text_dataset_tokenizer.decode(
                batch_data.question_ids[0, :], skip_special_tokens=True
            )

            # DEBUG: Also show what text_dataset_tokenizer would decode (for comparison)
            generated_text_wrong = self.text_dataset_tokenizer.decode(
                generated_tokens, skip_special_tokens=True
            )
            print(f"\n=== DECODING COMPARISON ===")
            print(f"Generated (processor tokenizer - CORRECT): '{generated_text}'")
            print(
                f"Generated (text_dataset tokenizer - WRONG): '{generated_text_wrong}'"
            )
            # DEBUG: Final output
            print(f"\nGenerated {len(generated_tokens)} tokens")
            print(f"Generated text: '{generated_text}'")
            print(f"True question: '{question_text}'")
            print("=" * 50 + "\n")

            return generated_text, question_text

    def predict_step(
        self,
        batch: list,
        _,
        dataloader_idx=0,
    ) -> Tuple[str, str] | Tuple[torch.Tensor, torch.Tensor]:
        generated_text, question_text = self.generate_step(batch, use_kv_cache=False)
        return generated_text, question_text

        # self.model_args.optimize_for_true_question_only = (
        #     False  # ensure we get logits for all questions for evaluation
        # )
        # (
        #     labels,
        #     unused_loss,
        #     logits,
        #     unused_unordered_labels,
        #     unused_unordered_logits,
        # ) = self.shared_step(batch)
        # if logits.ndim == 1:
        #     logits = logits.unsqueeze(0)
        # probs = logits.softmax(dim=1)

        # if self.num_classes == 2:
        #     probs = probs[:, 1]
        # return labels, probs

    def trim_sequence(self, sequence, masks, mask_value=0):
        if masks.dim() == 2:
            longest_sequence = (masks != mask_value).sum(dim=1).max()
            sequence = sequence[:, :longest_sequence, ...]
            masks = masks[..., :longest_sequence]
            return sequence, masks
        elif masks.dim() == 1:
            longest_sequence = (masks != mask_value).sum()
            sequence = sequence[:longest_sequence, ...]
            masks = masks[:longest_sequence]
            return sequence, masks
        else:
            raise ValueError(f"Invalid mask shape: {masks.shape}")


def trim_scanpath_and_fixation_features(
    scanpath: torch.Tensor,
    fixation_features: torch.Tensor,
    scanpath_pads: torch.Tensor,
):
    shortest_scanpath_pad = scanpath_pads.min()
    longest_batch_scanpath: int = int(MAX_SCANPATH_LENGTH - shortest_scanpath_pad)

    scanpath = scanpath[..., :longest_batch_scanpath]
    fixation_features = fixation_features[..., :longest_batch_scanpath, :]
    return scanpath, fixation_features


def split_list_by_value(lst, value):
    return [list(y) for x, y in itertools.groupby(lst, lambda z: z == value) if not x]
