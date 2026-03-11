import json
from pathlib import Path

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

GPT_API_KEY = "YOUR KEY HERE"

# Initialize the OpenAI client (ensure your API key is set appropriately)
client = OpenAI(
    api_key=GPT_API_KEY
)  # Alternatively, set the API key via environment variable

df = pd.read_csv(
    "ln_shared_data/question-decoding-results/+data=Hunting,+data_path=onestop_v1,+model=ScanpathSyntaxArgs,+trainer=Unsloth,trainer.wandb_job_type=hyperparameter_sweep_ScanpathSyntaxArgs/scanpath_syntax_with_generation_evaluation.csv"
)[["subjects", "items", "paragraph"]]

print("Data shape:", df.shape)
print(df.head())

USER_PROMPT_PREFIX = (
    "You will receive a list of paragraphs, each with an index. "
    "Generate one clear, informative question for each paragraph. "
    "Return your answers in the required JSON format under 'generated_questions'."
)


# Define the function schema for generating a question from a paragraph.
generate_question_function_schema = {
    "name": "generate_question",
    "description": "Generate a question from each given paragraph.",
    "parameters": {
        "type": "object",
        "properties": {
            "generated_questions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "index": {
                            "type": "integer",
                            "description": "The index of the sample in the input array.",
                        },
                        "generated_question": {
                            "type": "string",
                            "description": "The generated question for the given paragraph.",
                        },
                    },
                    "required": ["index", "generated_question"],
                },
            }
        },
        "required": ["generated_questions"],
    },
}


def build_question_generation_input(df: pd.DataFrame) -> list:
    """
    Build input data for GPT question generation from the DataFrame.
    Each dictionary contains the row index and the paragraph text.
    """
    return [{"index": idx, "paragraph": row["paragraph"]} for idx, row in df.iterrows()]


def generate_questions_with_gpt(
    df: pd.DataFrame,
    api_key: str,
    model: str = "gpt-4o",
    seed: int = 42,
    user_prompt_prefix: str = USER_PROMPT_PREFIX,
    system_prompt: str = "You are an expert question generator.",
) -> pd.DataFrame:
    """
    Use GPT to generate a question from each paragraph in the DataFrame.

    Parameters:
        df (pd.DataFrame): DataFrame containing a 'paragraph' column.
        api_key (str): Your OpenAI API key.
        model (str): The GPT model to use.
        seed (int): Seed for reproducibility.
        user_prompt_prefix (str): Text prefix for the user prompt.
        system_prompt (str): The system prompt.

    Returns:
        pd.DataFrame: Original DataFrame with an added 'generated_question' column.
    """
    # Initialize the GPT client.
    client = OpenAI(api_key=api_key)

    # Build input data using list comprehension.
    input_data = build_question_generation_input(df)
    # Create compact JSON (no indent) to speed up processing.
    input_json = json.dumps(input_data, ensure_ascii=False)
    full_user_prompt = f"{user_prompt_prefix}\n\nInput data:\n{input_json}"

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": full_user_prompt},
            ],
            functions=[generate_question_function_schema],
            function_call={"name": "generate_question"},
            seed=seed,
        )

        # Get the function_call from the response.
        function_call = response.choices[0].message.function_call
        if not function_call:
            raise ValueError("No function call found in the response.")

        arguments = function_call.arguments
        if not arguments:
            raise ValueError("No arguments found in the function call.")

        parsed = json.loads(arguments)
        generated_questions = parsed.get("generated_questions", [])

        if not generated_questions:
            raise ValueError("No generated questions returned from GPT.")

        # Update the DataFrame with the generated questions.
        df["gpt_generated_question"] = None
        for item in generated_questions:
            idx = item.get("index")
            question = item.get("generated_question")
            if idx is not None and question:
                df.at[idx, "gpt_generated_question"] = question
            else:
                print(f"Idx: {idx}, Question: {question}")

        return df

    except Exception as e:
        print("Error during GPT call:", e)
        return df


# Process the DataFrame in batches for improved performance.
df_example = df
batch_size = 100
save_fldr = Path("ln_shared_data/question-decoding-results/gpt_generated_questions")
save_fldr.mkdir(exist_ok=True)
results = []
for i in tqdm(range(0, len(df_example), batch_size)):
    # Use .copy() to avoid SettingWithCopy warnings and ensure a fresh DataFrame for each batch.
    df_batch = df_example.iloc[i : i + batch_size].copy()
    df_ans = generate_questions_with_gpt(df_batch, GPT_API_KEY)
    # Save the results to a CSV file.
    df_ans.to_csv(save_fldr / f"gpt_generated_questions_{i}.csv", index=False)
    results.append(df_ans.copy())


df_with_generated = pd.concat(results)

df_with_generated.to_csv(save_fldr / "gpt_generated_questions.csv", index=False)
