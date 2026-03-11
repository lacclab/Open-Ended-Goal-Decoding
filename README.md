# Decoding Open-Ended Information Seeking Goals from Eye Movements in Reading

[![python](https://img.shields.io/badge/Python-3.12-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org)

## Introduction

Welcome to the Decoding Open-Ended Information Seeking Goals from Eye Movements in Reading project! This repository contains code and resources for decoding Open-Ended Information Seeking Goals from eye movement data using machine learning models.


## Data

[OneStop Eye Movements dataset](https://github.com/lacclab/OneStop-Eye-Movements)

## Getting Started

### Prerequisites

- [Mamba](https://github.com/conda-forge/miniforge#mambaforge) or Conda

### Setup

1. **Clone the Repository**

    Start by cloning the repository to your local machine:

    ```bash
    git clone https://github.com/lacclab/Open-Ended-Goal-Decoding.git
    cd Open-Ended-Goal-Decoding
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


## Note

This project was developed with the assistance of GitHub Copilot, an AI-powered coding assistant for code completion only. All generated code was carefully reviewed.

