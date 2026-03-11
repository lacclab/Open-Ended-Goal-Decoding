# Decoding Open-Ended Information Seeking Goals from Eye Movements in Reading

[![python](https://img.shields.io/badge/Python-3.12-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org)
[![Ruff](https://github.com/lacclab/Cognitive-State-Decoding/actions/workflows/ruff.yml/badge.svg?branch=main)](https://github.com/lacclab/Cognitive-State-Decoding/actions/workflows/ruff.yml)

## Introduction

Welcome to the Decoding Open-Ended Information Seeking Goals from Eye Movements in Reading project! This repository contains code and resources for decoding Open-Ended Information Seeking Goals from eye movement data using machine learning models.

- [Data](#data)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Adding a New Model](#adding-a-new-model)
- [Adding a New Task](#adding-a-new-task)

See [Adding a New Model](#adding-a-new-model) on how to add additional models and [Adding a New Task](#adding-a-new-task) on how to add additional tasks.

## Data

[OneStop Eye Movements dataset](https://github.com/lacclab/OneStop-Eye-Movements)

## Getting Started

### Prerequisites

- [Mamba](https://github.com/conda-forge/miniforge#mambaforge) or Conda

### Setup

1. **Clone the Repository**

    Start by cloning the repository to your local machine:

    ```bash
    git clone https://github.com/lacclab/Cognitive-State-Decoding.git
    cd Cognitive-State-Decoding
    ```

2. **Create a Virtual Environment**

    Create a new virtual environment using Mamba (or Conda) and install the dependencies:

    ```bash
    mamba env create -f environment.yml
    ```

3. **Get the Data**

    Download and extract the [OneStop Eye Movements dataset](https://github.com/lacclab/OneStop-Eye-Movements) following the instructions there.

4. **Log in to WandB**

    Log in to your [WandB](https://wandb.ai/) account to track and visualize the experiments:

    ```bash
    wandb login
    ```

    You'll be prompted to enter the API key from your WandB account.

## Usage

### Training

1. **Single Configuration:**

    Run the training script with custom parameters. You can override any configuration defined for the [models](src/configs/model_args/base_model_args.py), [trainer](src/configs/trainer_args.py), [data preprocessing](src/configs/data_args.py) and [data paths](src/configs/data_path_args.py) by prepending `+` to the variable, and any parameter (such as `trainer.max_epochs`) directly:

    ```bash
    python src/train.py \
    +trainer=CondPredBase \
    +model=RoberteyeConcatCondPredFixationsFreezedArgs \
    +data=Hunting \
    +data_path=onestop_v1 \
    trainer.max_epochs=10 
    # and any other overrides
    ```

    ```bash
    python src/train_ml.py \
    +model=LogRegBL1QPredMLArgs \
    +data=Hunting \
    +data_path=onestop_v1 \
    +trainer=CfirMLVanila \
    data.fold_index=0 \
    trainer.wandb_job_type=debug
    ```

    See the [Documentation](#documentation) for more information on the available parameters.

1. **Multiple Configurations / Folds:**

    1. Run the training + eval script with default parameters. This will perform training and predictions on the test set in a cross-validation setting:

        ```bash
        python scripts/run_wrapper.py
        ```

    1. Run the training script with custom data, model, and trainer options. You can choose to not perform cross-validation by adding the `--single_run` flag.
    Add `--skip_train` to skip training and only perform predictions on the test set. Add `--skip_eval` to skip evaluation and only perform training.
    If you want the terminal pane to close after the run, add the `--do_not_keep_pane_alive` flag:

        ```bash
        python scripts/run_wrapper.py --data_options "hunting" "gathering" --model_options "roberteye_duplicate_fixation" --trainer "shubi"
        ```

1. **Hyperparameter Tuning:**

    See detailed instructions [here](scripts/SWEEPS_README.md).

1. **Evaluation on Test Set:**

   To evaluate on the test set, follow these steps:

     - **Prepare and run the evaluation script**: Use the `scripts/eval_wrapper.sh` script to set up the evaluation paths and parameters. This script will iterate over the defined data and models, setting the appropriate environment variables and running the `src/eval.py` script for each combination. The evaluation results will be saved in the specified output directory. You can find the trial-level test results in a CSV file named `trial_level_test_results.csv` within the output directory.
     - **Check the results**: Run the `notebooks/display_results.ipynb` notebook to see the metrics.

## Adding a New Model

Follow these steps to add a new model:

1. **Create Model Class:** In the `src/models` directory, create a new Python file. In this file, define a class that inherits from `BaseModel` and implements the following methods:
    - `forward`: This method should define the forward pass of your model.
    - `shared_step`: This method should define the entire forward process. It should call the `forward` method, calculate the loss and metrics, and return `ordered_label, loss, ordered_logits`. See existing models for examples.

2. **Update ModelNames Enum:** Add a new entry to the `ModelNames` enum in `src/configs/enums.py`. This will be the identifier for your model.

3. **Update Model Configurations:** In the `src/configs/model_args.py` file, perform the following steps:
    - Create a new class that inherits from `BaseModelArgs`. This class should (at least) define any variables that are marked as `MISSING` in the `BaseModelArgs` class.
    - Add your new class to the `register_model_configs` function.

4. **Update Model Mapping Enum:** Add a new entry for your model to the `ModelMapping` enum in `src/configs/config.py`. This will allow your model to be selected based on the configuration.

## Adding a New Task

To add a new task, follow these steps:

- **Define the new task in the configuration files**: Update the relevant configuration files in the `src/configs` directory to include the new task. This includes files like `src/configs/constants.py`, `src/configs/data_args.py`, `src/configs/data_path_args.py`, `src/configs/main_config.py`, and `src/configs/prediction_modes.py`.
- **Update the `PredMode` enum**: Add a new entry for the task in the `PredMode` enum in `src/configs/constants.py`.
- **Create a new prediction configuration class**: Define a new configuration class for the task in `src/configs/prediction_modes.py`. This class should inherit from `PredCfg` and specify the relevant attributes for the new task.
- **Update the data arguments**: If necessary, update the data arguments in `src/configs/data_args.py` to handle any specific requirements for the new task.
- **Update the data path arguments**: If necessary, update the data path arguments in `src/configs/data_path_args.py` to handle any specific requirements for the new task.
- **Update the main configuration**: Update the main configuration in `src/configs/main_config.py` to include the new task.
- **Implement the task in the models**: Update the relevant models in the `src/models` directory to handle the new task. This may involve updating existing models or creating new models.
- **Update the trainer arguments**: If necessary, update the trainer arguments in `src/configs/trainer_args.py` to handle any specific requirements for the new task.
- **Update the README**: Update the `README.md` file to include information about the new task.

## Documentation

To locally generate the documentation:

Install:

```bash
pip install mkdocs mkdocs-material 'mkdocstrings[python]' mkdocs-gen-files mkdocs-literate-nav
```

Then run:

```bash
mkdocs serve
```

## Note

This project was developed with the assistance of GitHub Copilot, an AI-powered coding assistant for code completion only. All generated code was carefully reviewed.

## Contributing

Run `pre-commit install` to install the ruff pre-commit hook.


1. Create data:
```bash
python notebooks/question-decoding/question-decoding_scanpath-syntax.py --save_dir="ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final/" --template="fixations_next_sac"

python notebooks/question-decoding/question-decoding_scanpath-syntax.py --save_dir="ln_shared_data/question-decoding-data/DalEyeLlama_Scanpaths_Input_final/" --template="words_saccades"

python notebooks/question-decoding/merge_representations.py
```

2. Run models:
```bash
bash simple_distributed_training.sh
```

3. merge folds

```bash
python concat_predictions.py
```

4. Add QA accuracy and UIUC categories in `question_reconstruction_annotation.ipynb`.

5. Get bootstrap results: `question_reconstruction_evaluation.ipynb`.

5. Plot question reconstruction `plot_question_reconstruction.py`.

6. Display selection accuracy: `display_results_question_prediction.ipynb`.




## Annotation Pipeline

0. Get model outputs to:
    model_path = f"ln_shared_data/question-decoding-results/+data=Hunting,+data_path=onestop_v1,+model={model_name},+trainer=Unsloth,trainer.wandb_job_type=hyperparameter_sweep_{model_name}/trial_level_test_results.csv"

Should have columns:         [
            "generated_text", 
            "subjects", 
            "items",
            "eval_regime",
            "eval_type",
            "fold_index", 
        ]

<!-- `python concat_gemini_predictions.py Gemini_few_shot --shot_type few_shot` -->
<!-- `python concat_gemini_predictions.py Gemini_zero_shot --shot_type zero_shot` -->
<!-- `python concat_gemini_predictions.py Gemini_arbitrary --shot_type arbitrary` -->
<!-- concat_gpt_predictions.py -->

1. run `python notebooks/question-decoding/question_reconstruction_annotation.py <model_name> <model_path>`.  Saves output to outputs/{model_name}.csv.

<!-- python notebooks/question-decoding/question_reconstruction_annotation.py GPT_only_text ln_shared_data/question-decoding-results/GPT_only_text/trial_level_test_results.csv
python notebooks/question-decoding/question_reconstruction_annotation.py Gemini_few_shot -->
<!-- python notebooks/question-decoding/question_reconstruction_annotation.py Gemini_zero_shot -->
<!-- python notebooks/question-decoding/question_reconstruction_annotation.py Gemini_arbitrary -->

1.2 move from outputs to notebooks/question-decoding/outputs
<!-- mv outputs/Gemini_few_shot.csv notebooks/question-decoding/outputs -->
<!-- mv outputs/LLaVA.csv notebooks/question-decoding/outputs -->
<!-- mv outputs/GPT_only_text.csv notebooks/question-decoding/outputs -->
mv outputs/LLaVA_text_only.csv notebooks/question-decoding/outputs

1.3 run merge_outputs.py (update the model name list inside)
python notebooks/question-decoding/merge_outputs.py


python notebooks/question-decoding/statistical_tests.py


2. Run `python evaluate_single_question_type.py --question_type <model_name>_generated --n_bootstrap 1000`
cd notebooks/question-decoding

<!-- python evaluate_single_question_type.py --question_type Gemini_few_shot_generated --n_bootstrap 1000 -->
<!-- python evaluate_single_question_type.py --question_type Gemini_zero_shot_generated --n_bootstrap 1000 -->
<!-- python evaluate_single_question_type.py --question_type Gemini_arbitrary_generated --n_bootstrap 1000 -->
python evaluate_single_question_type.py --question_type LLaVA_generated --n_bootstrap 1000
<!--  python evaluate_single_question_type.py --question_type GPT_only_text_generated --n_bootstrap 1000 -->

python evaluate_single_question_type_mixed_effects.py --question_type LLaVA_generated 
python evaluate_single_question_type_mixed_effects.py --question_type Gemini_few_shot_generated
python evaluate_single_question_type_mixed_effects.py --question_type Gemini_zero_shot_generated
python evaluate_single_question_type_mixed_effects.py --question_type Gemini_arbitrary_generated
python evaluate_single_question_type_mixed_effects.py --question_type GPT_only_text_generated
python evaluate_single_question_type_mixed_effects.py --question_type distractor_diff
python evaluate_single_question_type_mixed_effects.py --question_type distractor_same
python evaluate_single_question_type_mixed_effects.py --question_type gpt_generated
python evaluate_single_question_type_mixed_effects.py --question_type 4o_generated
python evaluate_single_question_type_mixed_effects.py --question_type f1_generated
python evaluate_single_question_type_mixed_effects.py --question_type arbitrary

TODO python plot_question_reconstruction.py
TODO python results_to_latex_benchmark.py 



ln_shared_data/question-decoding-llava-generation-v2/+data=Hunting,+data_path=onestop_v1,+model=LlavaOneStopQPredOptTrueQOnlyTextArgs,+trainer=QuestionGenerationTrainerArgs,trainer.wandb_job_type=swp_LlavaOneStopQPredOptTrueQOnlyTextArgs/trial_level_test_generation_results.csv

ln_shared_data/question-decoding-llava-generation-v2/+data=Hunting,+data_path=onestop_v1,+model=LlavaOneStopQPredOptTrueQOnlyTextArgs,+trainer=QuestionGenerationTrainerArgs,trainer.wandb_job_type=swp_LlavaOneStopQPredOptTrueQOnlyTextArgs/trial_level_test_generation_results.csv