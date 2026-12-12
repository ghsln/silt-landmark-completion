import pandas as pd
import ast
import random
import os

INPUT_PATH = "inputs/WLASL100/MediaPipe_data/x-y/WLASL100_test.csv"
OUTPUT_DIR = "inputs/WLASL100/MediaPipe_data/x-y/masked_test"

MASKING_PERCENTAGES = [10, 20, 30]
NUM_LANDMARKS = 75
RANDOM_SEED = 42

def masked_landmark_indices(num_videos, masking_percentage):
    """Replay the landmark indices used in each row of a masked test CSV."""
    rng = random.Random(RANDOM_SEED)
    num_to_mask = int(NUM_LANDMARKS * masking_percentage / 100 + 0.5)
    for _ in range(num_videos):
        yield rng.sample(range(NUM_LANDMARKS), NUM_LANDMARKS)[:num_to_mask]

def mask_landmarks(df, masking_percentage):
    masked_df = df.copy()
    # Identify the 75 landmarks as coordinate pairs
    landmark_pairs = [
        (df.columns[i], df.columns[i + 1])
        for i in range(0, NUM_LANDMARKS * 2, 2)
    ]

    for row_index, selected in enumerate(masked_landmark_indices(len(masked_df), masking_percentage)):
        for landmark_index in selected:
            x_col, y_col = landmark_pairs[landmark_index]

            # Replace both coordinates across all frames
            masked_df.at[row_index, x_col] = str(
                [0.5] * len(ast.literal_eval(masked_df.at[row_index, x_col]))
            )
            masked_df.at[row_index, y_col] = str(
                [0.5] * len(ast.literal_eval(masked_df.at[row_index, y_col]))
            )

    return masked_df

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    original_df = pd.read_csv(INPUT_PATH)

    for percentage in MASKING_PERCENTAGES:
        masked_df = mask_landmarks(original_df, percentage)

        output_path = os.path.join(
            OUTPUT_DIR,
            f"WLASL100_test_masked_{percentage}.csv"
        )

        masked_df.to_csv(output_path, index=False)

        print(f"Saved {percentage}% masked dataset: {output_path}")

if __name__ == "__main__":
    main()
