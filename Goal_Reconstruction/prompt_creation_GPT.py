import json
import os
import random
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import accuracy_score, classification_report
from tap import Tap

from csd_scripts.saccades_syntax import add_features

SYSTEM_MESSAGE_GPT = """Task Description:

You will be given data from an eye-tracking for reading experiment in which participants first read a question about a paragraph, then read the paragraph, and finally answered the question. 

Input: You will be provided with a paragraph and eye movements of a single participant over that paragraph. 
Output: Your task is to generate the question that was presented to the participant prior to reading the paragraph.

Eye Movements Representation:
You will receive the eye movements data for the paragraph formatted as a list of fixation-level features:
[fixated word index, fixated word, fixation duration in ms, direction of next saccade (backward / within / forward)]

Instructions:
Output only the original question presented to the reader, matching it as best as you can. DO NOT include any additional commentary or explanation.
"""

# Constants - Updated to include saccade count columns
BASIC_USED_COLS = [
    "participant_id",
    "unique_paragraph_id",
    "article_batch",
    "article_id",
    "question_preview",
    "same_critical_span",
    "question",
    "lonely_question",
    "couple_question_1",
    "couple_question_2",
    "paragraph",
]

FIXATIONS_USED_COLS = BASIC_USED_COLS + [
    "CURRENT_FIX_INTEREST_AREA_LABEL",
    "CURRENT_FIX_DURATION",
    "CURRENT_FIX_INDEX",
    "CURRENT_FIX_INTEREST_AREA_INDEX",
    "NEXT_FIX_INTEREST_AREA_INDEX",
    "CURRENT_FIX_X",
    "CURRENT_FIX_Y",
    "CURRENT_FIX_NEAREST_INTEREST_AREA",
    "critical_span_indices",
    "PREVIOUS_SAC_DIRECTION",
]

WORDS_USED_COLS = BASIC_USED_COLS + [
    "IA_ID",
    "IA_LABEL",
    "word_length",
    "wordfreq_frequency",
    "IA_DWELL_TIME",
    "IA_FIXATION_COUNT",
    "IA_FIRST_RUN_DWELL_TIME",
    # Added saccade count columns
    "IA_REGRESSION_IN_COUNT",
    "IA_REGRESSION_OUT_FULL_COUNT",
    "IA_RUN_COUNT",
]


# Enhanced Configuration System
class DataType(Enum):
    FIXATIONS = "fixations"
    WORDS = "words"


class PromptTemplate(Enum):
    TEXT_ONLY = "text_only"
    BASIC_FIXATIONS = "basic_fixations"
    DETAILED_FIXATIONS = "detailed_fixations"
    BASIC_WORDS = "basic_words"
    DETAILED_WORDS = "detailed_words"
    WORDS_SACCADES = "words_saccades"
    FIXATIONS_NEXT_SAC = "fixations_next_sac"
    CUSTOM = "custom"


class Feature(Enum):
    WORD = "word"
    WORD_INDEX = "word_index"
    DURATION = "duration"
    SACCADE_DIRECTION = "saccade_direction"
    SKIPPED_WORDS = "skipped_words"
    TOTAL_DWELL_TIME = "total_dwell_time"
    FIRST_RUN_DWELL_TIME = "first_run_dwell_time"
    INCOMING_FORWARD_SACCADES = "incoming_forward_saccades"
    INCOMING_BACKWARD_SACCADES = "incoming_backward_saccades"
    OUTGOING_FORWARD_SACCADES = "outgoing_forward_saccades"
    OUTGOING_BACKWARD_SACCADES = "outgoing_backward_saccades"
    NEXT_SACCADE_DIRECTION = "next_saccade_direction"
    TEXTUAL_MATERIAL_BETWEEN = "textual_material_between"


class Ordering(Enum):
    NONE = "none"
    DURATION_DESC = "duration_desc"
    TOTAL_DWELL_DESC = "total_dwell_desc"
    FIRST_RUN_DESC = "first_run_desc"


class Context(Enum):
    NONE = "none"
    PARAGRAPH = "paragraph"
    FULL_CONTEXT = "full_context"


@dataclass
class PromptConfig:
    """Configuration for prompt generation"""

    data_type: DataType
    template: PromptTemplate
    features: List[Feature]
    ordering: Ordering = Ordering.NONE
    context: Context = Context.NONE
    include_numbers: bool = True


# Enhanced predefined template configurations
TEMPLATE_CONFIGS = {
    PromptTemplate.TEXT_ONLY: PromptConfig(
        data_type=DataType.FIXATIONS,
        template=PromptTemplate.TEXT_ONLY,
        features=[],
        context=Context.NONE,
    ),
    PromptTemplate.BASIC_FIXATIONS: PromptConfig(
        data_type=DataType.FIXATIONS,
        template=PromptTemplate.BASIC_FIXATIONS,
        features=[Feature.WORD, Feature.WORD_INDEX, Feature.DURATION],
        context=Context.NONE,
    ),
    PromptTemplate.DETAILED_FIXATIONS: PromptConfig(
        data_type=DataType.FIXATIONS,
        template=PromptTemplate.DETAILED_FIXATIONS,
        features=[
            Feature.WORD,
            Feature.WORD_INDEX,
            Feature.DURATION,
            Feature.SACCADE_DIRECTION,
        ],
        context=Context.PARAGRAPH,
        ordering=Ordering.DURATION_DESC,
    ),
    PromptTemplate.BASIC_WORDS: PromptConfig(
        data_type=DataType.WORDS,
        template=PromptTemplate.BASIC_WORDS,
        features=[Feature.WORD, Feature.WORD_INDEX, Feature.TOTAL_DWELL_TIME],
        context=Context.NONE,
    ),
    PromptTemplate.DETAILED_WORDS: PromptConfig(
        data_type=DataType.WORDS,
        template=PromptTemplate.DETAILED_WORDS,
        features=[
            Feature.WORD,
            Feature.WORD_INDEX,
            Feature.TOTAL_DWELL_TIME,
            Feature.FIRST_RUN_DWELL_TIME,
        ],
        context=Context.PARAGRAPH,
        ordering=Ordering.TOTAL_DWELL_DESC,
    ),
    # FIXED: WORDS_SACCADES now uses WORDS data type with direct saccade columns
    PromptTemplate.WORDS_SACCADES: PromptConfig(
        data_type=DataType.WORDS,  # Back to WORDS since we have direct saccade data
        template=PromptTemplate.WORDS_SACCADES,
        features=[
            Feature.WORD_INDEX,
            Feature.WORD,
            Feature.TOTAL_DWELL_TIME,
            Feature.INCOMING_FORWARD_SACCADES,
            Feature.INCOMING_BACKWARD_SACCADES,
            Feature.OUTGOING_FORWARD_SACCADES,
            Feature.OUTGOING_BACKWARD_SACCADES,
        ],
        context=Context.PARAGRAPH,
    ),
    PromptTemplate.FIXATIONS_NEXT_SAC: PromptConfig(
        data_type=DataType.FIXATIONS,
        template=PromptTemplate.FIXATIONS_NEXT_SAC,
        features=[
            Feature.WORD_INDEX,
            Feature.WORD,
            Feature.DURATION,
            Feature.NEXT_SACCADE_DIRECTION,
            Feature.TEXTUAL_MATERIAL_BETWEEN,
        ],
        context=Context.PARAGRAPH,
    ),
}


class OptimizedUniversalPromptBuilder:
    """Optimized unified prompt builder with performance improvements"""

    def __init__(self, config: PromptConfig):
        self.config = config
        # Pre-compile direction mapping for faster lookup
        self.direction_map = {
            "RIGHT": "forward",
            "LEFT": "backward",
            "UP": "forward",
            "DOWN": "backward",
            ".": "intra-word",
        }
        # Cache for paragraph words to avoid repeated splitting
        self._paragraph_words_cache = {}

    def _clean_word_label(self, word_label: str) -> str:
        """Clean word labels by removing embedded quotes and normalizing"""
        if pd.isna(word_label) or word_label is None:
            return ""

        word_str = str(word_label).strip()

        # Remove embedded quotes that are already in the data
        # Handle cases like ""Poland's"" -> Poland's
        if word_str.startswith('""') and word_str.endswith('""'):
            word_str = word_str[2:-2]
        elif word_str.startswith('"') and word_str.endswith('"'):
            word_str = word_str[1:-1]

        # Escape any remaining internal quotes
        word_str = word_str.replace('"', '\\"')

        return word_str

    def _get_paragraph_words(self, group_data) -> List[str]:
        """Efficiently get paragraph words with caching"""
        # Use the first paragraph in the group (they should all be the same)
        paragraph = group_data["paragraph"].iloc[0]

        # Create a simple cache key
        cache_key = hash(paragraph)

        if cache_key not in self._paragraph_words_cache:
            # Split paragraph into words, handling common punctuation
            # This is a simple split - you might want to use more sophisticated tokenization
            words = paragraph.split()
            self._paragraph_words_cache[cache_key] = words

        return self._paragraph_words_cache[cache_key]

    def _get_words_between_indices_from_paragraph(
        self, paragraph_words: List[str], start_idx: int, end_idx: int
    ) -> str:
        """Efficiently get words between indices using paragraph text"""
        if pd.isna(start_idx) or pd.isna(end_idx) or start_idx == end_idx:
            return ""

        start_idx = int(start_idx)
        end_idx = int(end_idx)

        if start_idx == end_idx:
            return ""

        # Get the range of words between the indices
        # Note: word indices are typically 0-based or 1-based, adjust accordingly
        min_idx = min(start_idx, end_idx)
        max_idx = max(start_idx, end_idx)

        # Handle bounds checking efficiently
        if min_idx < -1 or max_idx > len(paragraph_words):
            # Try to get what we can within bounds
            min_idx = max(-1, min_idx)
            max_idx = min(len(paragraph_words), max_idx)

        # Extract words between indices (exclusive of endpoints)
        # Assuming word indices are 0-based
        if min_idx + 1 < max_idx:
            words_between = paragraph_words[min_idx + 1 : max_idx]
            return " ".join(words_between)

        return ""

    def build_group_prompt(self, group_data):
        if self.config.template == PromptTemplate.TEXT_ONLY:
            return self._build_text_only_prompt(group_data)
        elif self.config.template == PromptTemplate.WORDS_SACCADES:
            return self._build_words_saccades_prompt_optimized(group_data)
        elif self.config.template == PromptTemplate.FIXATIONS_NEXT_SAC:
            return self._build_fixations_next_sac_prompt_optimized(group_data)
        elif self.config.data_type == DataType.FIXATIONS:
            return self._build_fixations_prompt_optimized(group_data)
        elif self.config.data_type == DataType.WORDS:
            return self._build_words_prompt_optimized(group_data)
        else:
            raise ValueError(f"Unsupported configuration: {self.config}")

    def _build_text_only_prompt(self, group_data):
        return group_data["paragraph"].iloc[0]

    def _build_words_saccades_prompt_optimized(self, group_data):
        """COMPLETELY REWRITTEN: Uses direct saccade data from columns"""
        parts = []

        # Add context if requested
        if self.config.context == Context.PARAGRAPH:
            parts.extend(
                [
                    "Paragraph:\n",
                    group_data["paragraph"].iloc[0],
                    "\nWord data:\n",
                ]
            )

        # Extract data efficiently using vectorized operations
        word_indices = group_data["IA_ID"].values
        word_labels = group_data["IA_LABEL"].values
        total_durations = group_data["IA_DWELL_TIME"].values

        # Extract saccade counts directly from columns - much more accurate!
        regression_in = group_data["IA_REGRESSION_IN_COUNT"].values  # Incoming backward
        regression_out = group_data[
            "IA_REGRESSION_OUT_FULL_COUNT"
        ].values  # Outgoing backward
        run_counts = group_data["IA_RUN_COUNT"].values

        # Calculate forward saccades as per your formula (element-wise max with zero)
        incoming_forward = np.maximum(0, run_counts - regression_in)  # Incoming forward
        outgoing_forward = np.maximum(
            0, run_counts - regression_out
        )  # Outgoing forward

        # Build data points efficiently
        data_points = []
        for i in range(len(word_indices)):
            if pd.isna(word_indices[i]) or pd.isna(word_labels[i]):
                continue

            # Clean the word
            clean_word = self._clean_word_label(word_labels[i])

            point = (
                int(word_indices[i]),
                [
                    int(word_indices[i]),
                    f"{clean_word}",
                    int(total_durations[i]),
                    int(incoming_forward[i]),  # Incoming forward saccades
                    int(regression_in[i]),  # Incoming backward saccades
                    int(outgoing_forward[i]),  # Outgoing forward saccades
                    int(regression_out[i]),  # Outgoing backward saccades
                ],
            )
            data_points.append(point)

        # Sort by word index
        data_points.sort(key=lambda x: x[0])

        # Efficient string joining
        formatted_points = [str(point[1]) for point in data_points]
        parts.append("[" + ", ".join(formatted_points) + "]")

        return "".join(parts)

    def _build_fixations_next_sac_prompt_optimized(self, group_data):
        """FIXED: Optimized version using paragraph text instead of word map"""
        parts = []

        # Add context if requested
        if self.config.context == Context.PARAGRAPH:
            parts.extend(
                [
                    "Paragraph:\n",
                    group_data["paragraph"].iloc[0],
                    "\nFixations data:\n",
                ]
            )

        # Sort once and extract arrays
        sorted_data = group_data.sort_values("CURRENT_FIX_INDEX")
        word_indices = sorted_data["CURRENT_FIX_INTEREST_AREA_INDEX"].values
        word_labels = sorted_data["CURRENT_FIX_INTEREST_AREA_LABEL"].values
        durations = sorted_data["CURRENT_FIX_DURATION"].values

        # Get paragraph words once for efficiency
        paragraph_words = self._get_paragraph_words(group_data)

        # Process data efficiently
        data_points = []
        for i in range(len(word_indices)):
            current_word_idx = word_indices[i]
            current_word = word_labels[i]
            duration = durations[i]

            if pd.isna(current_word_idx) or pd.isna(current_word):
                continue

            # Clean the current word
            clean_current_word = self._clean_word_label(current_word)

            # Determine next saccade direction efficiently
            next_saccade_dir = "unknown"
            words_between_text = ""

            if i < len(word_indices) - 1:
                next_word_idx = word_indices[i + 1]

                if not pd.isna(next_word_idx):
                    current_idx = int(current_word_idx)
                    next_idx = int(next_word_idx)

                    if next_idx > current_idx:
                        next_saccade_dir = "forward"
                    elif next_idx < current_idx:
                        next_saccade_dir = "backward"
                    else:
                        next_saccade_dir = "within"

                    # Get words between using paragraph text
                    words_between_text = self._get_words_between_indices_from_paragraph(
                        paragraph_words, current_word_idx, next_word_idx
                    )

            # Format the point properly
            point = [
                int(current_word_idx),
                f"{clean_current_word}",
                f"{int(duration)}",
                next_saccade_dir,
                # f"{words_between_text}",
            ]
            data_points.append(str(point))

        # Efficient string joining
        parts.append("[" + ", ".join(data_points) + "]")
        return "".join(parts)

    def _build_fixations_prompt_optimized(self, group_data):
        """Optimized version of fixations prompt builder"""
        parts = []

        # Add context if requested
        if self.config.context == Context.PARAGRAPH:
            parts.extend(
                [
                    "Paragraph:\n\n",
                    group_data["paragraph"].iloc[0],
                    "\n\n Fixations data:\n\n",
                ]
            )

        # Extract data efficiently using vectorized operations
        feature_data = {}
        if Feature.WORD in self.config.features:
            # Clean word labels
            raw_words = group_data["CURRENT_FIX_INTEREST_AREA_LABEL"].values
            feature_data["word"] = [self._clean_word_label(w) for w in raw_words]
        if Feature.WORD_INDEX in self.config.features:
            feature_data["index"] = group_data["CURRENT_FIX_INTEREST_AREA_INDEX"].values
        if Feature.DURATION in self.config.features:
            feature_data["duration"] = group_data["CURRENT_FIX_DURATION"].values
        if Feature.SACCADE_DIRECTION in self.config.features:
            directions = group_data.get(
                "PREVIOUS_SAC_DIRECTION", pd.Series([None] * len(group_data))
            )
            feature_data["saccade_dir"] = [
                self.direction_map.get(d, "unknown") for d in directions
            ]
        if Feature.SKIPPED_WORDS in self.config.features:
            feature_data["skipped"] = group_data.get(
                "NEXT_SAC_SKIPPED_WORDS", pd.Series([None] * len(group_data))
            ).values

        # Build data points efficiently
        data_points = []
        num_rows = len(group_data)

        for i in range(num_rows):
            point = {}
            for key, values in feature_data.items():
                point[key] = values[i] if i < len(values) else None
            data_points.append(point)

        # Apply ordering if needed
        if (
            self.config.ordering == Ordering.DURATION_DESC
            and "duration" in feature_data
        ):
            data_points.sort(key=lambda x: x.get("duration", 0) or 0, reverse=True)

        # Format output efficiently
        if not self.config.include_numbers and "word" in feature_data:
            formatted_parts = [
                str(point.get("word", "")) + " " for point in data_points
            ]
        else:
            formatted_parts = []
            for point in data_points:
                point_parts = []
                for key in ["index", "word", "duration", "saccade_dir"]:
                    if key in point and point[key] is not None:
                        point_parts.append(str(point[key]))
                if (
                    Feature.SKIPPED_WORDS in self.config.features
                    and "skipped" in point
                    and point["skipped"]
                ):
                    point_parts.append(f"(({point['skipped']}))")
                if point_parts:
                    formatted_parts.append(f"[{', '.join(point_parts)}], ")

        result = "".join(formatted_parts)
        return result.rstrip(", ") + "." if result.endswith(", ") else result.strip()

    def _build_words_prompt_optimized(self, group_data):
        """Optimized version of words prompt builder"""
        parts = []

        # Add context if requested
        if self.config.context == Context.PARAGRAPH:
            parts.extend(
                [
                    "Paragraph:\n\n",
                    group_data["paragraph"].iloc[0],
                    "\n\n Words data:\n\n",  # Fixed: should say "Words data" not "Fixations data"
                ]
            )

        # Extract data efficiently
        feature_data = {}
        if Feature.WORD in self.config.features:
            # Clean word labels
            raw_words = group_data["IA_LABEL"].values
            feature_data["word"] = [self._clean_word_label(w) for w in raw_words]
        if Feature.WORD_INDEX in self.config.features:
            feature_data["index"] = group_data["IA_ID"].values
        if Feature.TOTAL_DWELL_TIME in self.config.features:
            feature_data["total_dwell"] = group_data["IA_DWELL_TIME"].values
        if Feature.FIRST_RUN_DWELL_TIME in self.config.features:
            feature_data["first_run"] = group_data["IA_FIRST_RUN_DWELL_TIME"].values

        # Build data points efficiently
        data_points = []
        num_rows = len(group_data)

        for i in range(num_rows):
            point = {}
            for key, values in feature_data.items():
                point[key] = values[i] if i < len(values) else None
            data_points.append(point)

        # Apply ordering efficiently
        if (
            self.config.ordering == Ordering.TOTAL_DWELL_DESC
            and "total_dwell" in feature_data
        ):
            data_points.sort(key=lambda x: x.get("total_dwell", 0) or 0, reverse=True)
        elif (
            self.config.ordering == Ordering.FIRST_RUN_DESC
            and "first_run" in feature_data
        ):
            data_points.sort(key=lambda x: x.get("first_run", 0) or 0, reverse=True)

        # Format output efficiently using list comprehension
        formatted_parts = []
        for point in data_points:
            point_parts = []
            for key in ["word", "total_dwell", "first_run", "index"]:
                if key in point and point[key] is not None:
                    point_parts.append(str(point[key]))
            if point_parts:
                formatted_parts.append(f"[{', '.join(point_parts)}], ")

        result = "".join(formatted_parts)
        return result.rstrip(", ") + "." if result.endswith(", ") else result.strip()


def create_prompts_from_dataframe_optimized(
    fix_rep, trial_keys, limit=None, config=None
):
    """Optimized version with reduced memory allocation and faster processing"""
    if config is None:
        raise ValueError("config must be provided")

    builder = OptimizedUniversalPromptBuilder(config)
    grouped = fix_rep.groupby(trial_keys)

    # Pre-allocate result list for better memory management
    results = []

    for idx, (group_keys, group_data) in enumerate(grouped):
        participant_id, unique_paragraph_id, label, question = group_keys
        prompt = builder.build_group_prompt(group_data)

        # Access iloc once to reduce overhead
        first_row = group_data.iloc[0]

        results.append(
            {
                "true_question": question,
                "text": prompt,
                "system_message": SYSTEM_MESSAGE_GPT,
                "classification_label": int(label),
                "participant_id": participant_id,
                "unique_paragraph_id": unique_paragraph_id,
                "lonely_question": first_row["lonely_question"],
                "couple_question_1": first_row["couple_question_1"],
                "couple_question_2": first_row["couple_question_2"],
            }
        )

        if limit and idx + 1 >= limit:
            break

    return pd.DataFrame(results)


# Updated Args class
class Args(Tap):
    save_dir: str = "ln_shared_data/question-decoding-data/DalEyeGPT_Inputs/"
    template: str = "fixations_next_sac"  # fixations_next_sac (no ordering and no words in between) # words_saccades
    data_type: Optional[str] = None
    features: Optional[str] = None
    ordering: Optional[str] = None
    context: Optional[str] = None
    include_numbers: bool = True
    seed: int = 42
    manual_path_to_input_file: Optional[str] = None

    def get_prompt_config(self) -> PromptConfig:
        """Convert Args to PromptConfig"""
        template_enum = PromptTemplate(self.template)

        if template_enum == PromptTemplate.CUSTOM:
            if not all([self.data_type, self.features]):
                raise ValueError("Custom template requires data_type and features")

            config = PromptConfig(
                data_type=DataType(self.data_type),
                template=PromptTemplate.CUSTOM,
                features=[Feature(f.strip()) for f in self.features.split(",")],
                ordering=Ordering(self.ordering) if self.ordering else Ordering.NONE,
                context=Context(self.context) if self.context else Context.NONE,
                include_numbers=self.include_numbers,
            )
        else:
            config = TEMPLATE_CONFIGS[template_enum]

        return config


# Utility functions
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def get_metrics_result(test_df):
    """Evaluates classification results and prints metrics."""
    y_test = test_df.label
    y_pred = test_df.predictions
    logger.info("Classification Report:")
    logger.info(classification_report(y_test, y_pred))
    logger.info("Accuracy Score:", accuracy_score(y_test, y_pred))


def load_report(fixation_report, regime, fold, eval_type="val"):
    """Loads and processes data for the specified regime."""
    fixation_report = fixation_report.copy()
    indices = pd.read_csv(
        "data/folds_HuntingQPred/all_folds_subjects_items_HutingQPred.csv"
    )

    indices = indices.query(
        f"eval_regime == '{regime}' & eval_type == @eval_type & fold == {fold}"
    )
    fixation_report = fixation_report.merge(
        indices,
        on=["participant_id", "article_batch", "article_id"],
        how="inner",
    )
    logger.info(f"Finished loading '{regime}'. Number of rows: {len(fixation_report)}")
    return fixation_report


def get_data_optimized(regime_names, fold, config: PromptConfig):
    """Optimized data loading with better memory management"""
    if config.data_type == DataType.FIXATIONS:
        input_path = "ln_shared_data/onestop/OneStop_v1_20250126/lacclab_processed/fixations_Paragraph.csv"
        used_cols = FIXATIONS_USED_COLS
        if Feature.SKIPPED_WORDS in config.features:
            used_cols.append("NEXT_SAC_SKIPPED_WORDS")
        used_cols = list(set(used_cols))
    elif config.data_type == DataType.WORDS:
        input_path = "ln_shared_data/onestop/OneStop_v1_20250126/lacclab_processed/ia_Paragraph.csv"
        used_cols = WORDS_USED_COLS
    else:
        raise ValueError("data_type must be either 'fixations' or 'words'.")

    print(f"Loading data from {input_path}...")

    # Optimized data loading with specific dtypes where possible
    fix_full_rep = (
        pd.read_csv(
            input_path,
            engine="pyarrow",
            usecols=used_cols + ["practice_trial", "repeated_reading_trial"],
        )
        .query(
            "practice_trial == False & repeated_reading_trial == False & question_preview == True"
        )
        .drop(columns=["practice_trial", "repeated_reading_trial"])
    )
    if config.data_type == DataType.FIXATIONS:
        fix_full_rep = fix_full_rep.query("CURRENT_FIX_INTEREST_AREA_INDEX >= 0")

    fixation_report = fix_full_rep[used_cols].copy()

    # Load reports efficiently
    fix_reps = [
        load_report(
            fixation_report,
            regime,
            fold,
            eval_type="train" if regime == "train" else "val",
        )
        for regime in regime_names
        if regime != "all"
    ]

    test_fix_reps = [
        load_report(fixation_report, regime, fold, eval_type="test")
        for regime in regime_names
        if regime not in ["train", "all"]
    ]

    val_all_fix_rep = pd.concat([fix_reps[i] for i in [1, 2, 3]], ignore_index=True)
    fix_reps.append(val_all_fix_rep)

    test_all_fix_rep = pd.concat(test_fix_reps, ignore_index=True)
    fix_reps.extend(test_fix_reps)
    fix_reps.append(test_all_fix_rep)

    fix_reps_keys = [
        x[
            ["participant_id", "unique_paragraph_id", "same_critical_span"]
        ].drop_duplicates()
        for x in fix_reps
    ]

    if config.data_type == DataType.FIXATIONS:
        fix_full_rep = add_features(fix_full_rep)

    fix_reps = [
        fix_full_rep.merge(
            x,
            on=["participant_id", "unique_paragraph_id", "same_critical_span"],
            how="inner",
        )
        for x in fix_reps_keys
    ]

    fix_rep_train = fix_reps[0]
    fix_reps_val = [fix_reps[i] for i in range(1, 5)]
    fix_reps_test = [fix_reps[i] for i in range(5, 9)]

    trial_keys = [
        "participant_id",
        "unique_paragraph_id",
        "same_critical_span",
        "question",
    ]

    # Use optimized function
    train_df = create_prompts_from_dataframe_optimized(
        fix_rep_train, trial_keys, config=config
    )
    val_dfs = [
        create_prompts_from_dataframe_optimized(fix_rep_val, trial_keys, config=config)
        for fix_rep_val in fix_reps_val
    ]
    test_dfs = [
        create_prompts_from_dataframe_optimized(fix_rep_test, trial_keys, config=config)
        for fix_rep_test in fix_reps_test
    ]

    return train_df, val_dfs, test_dfs


def _create_unique_folder_name_based_on_config(config: PromptConfig) -> str:
    """Generate folder name from configuration"""
    parts = [
        config.template.value,
        config.data_type.value,
        config.ordering.value,
        config.context.value,
    ]
    if config.features:
        features_str = "_".join([f.value for f in config.features])
        parts.append(f"feat_{features_str}")

    return "_".join(parts)


# Main execution
if __name__ == "__main__":
    args = Args().parse_args()
    config = args.get_prompt_config()

    args.save_dir += _create_unique_folder_name_based_on_config(config)
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    logger.add(f"{save_dir}/creating_prompts.log", rotation="10 MB")
    logger.info(f"Configuration: {config}")
    logger.info(f"Save directory: {save_dir}")
    set_seed(args.seed)

    # Save configuration
    config_path = Path(save_dir) / "creating_prompts_config.json"
    with open(config_path, "w") as f:
        config_dict = {
            "template": config.template.value,
            "data_type": config.data_type.value,
            "features": [f.value for f in config.features],
            "ordering": config.ordering.value,
            "context": config.context.value,
            "include_numbers": config.include_numbers,
        }
        json.dump(config_dict, f, indent=4)

    for fold in range(10):
        logger.info(f"Fold: {fold}")
        os.makedirs(f"{save_dir}/folds/fold_{fold}", exist_ok=True)

        regime_names = [
            "train",
            "new_item",
            "new_subject",
            "new_item_and_subject",
            "all",
        ]

        # Use optimized data loading
        train_df, val_dfs, test_dfs = get_data_optimized(regime_names, fold, config)

        def add_features_to_df(df, regime: str, fold: int, eval_type: str):
            df["fold"] = fold
            df["eval_regime"] = regime
            df["eval_type"] = eval_type
            return df

        train_df = add_features_to_df(
            df=train_df, regime="train", fold=fold, eval_type="train"
        )
        val_dfs = [
            add_features_to_df(
                df=val_df, regime=regime_names[i + 1], fold=fold, eval_type="val"
            )
            for i, val_df in enumerate(val_dfs)
        ]
        test_dfs = [
            add_features_to_df(
                df=test_df, regime=regime_names[i + 1], fold=fold, eval_type="test"
            )
            for i, test_df in enumerate(test_dfs)
        ]
        # Save data
        train_df.to_csv(
            f"{save_dir}/folds/fold_{fold}/text_scanpaths_train_fold={fold}.csv",
            index=False,
        )

        for val_name, val_df in zip(regime_names[1:], val_dfs):
            val_df.to_csv(
                f"{save_dir}/folds/fold_{fold}/text_scanpaths_val_fold={fold}_regime={val_name}.csv",
                index=False,
            )

        for test_name, test_df in zip(regime_names[1:], test_dfs):
            test_df.to_csv(
                f"{save_dir}/folds/fold_{fold}/text_scanpaths_test_fold={fold}_regime={test_name}.csv",
                index=False,
            )
