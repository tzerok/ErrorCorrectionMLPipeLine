import os

RAW_DATA_PATH = './datasets/raw'

MODEL_DATA_PATH = './datasets/model_data/'

ERROR_DATA_PATH = './datasets/error'

DEBUG_DATA_PATH = './datasets/debug'

PROCESSED_DATA_PATH = './datasets/processed'

LABEL_CORRECTION_MODEL_PATH = './model/label_correction_model_less.pkl'

# Java heap of the Spark process that runs Deequ (default 1g is too small for large data).
# Override with an environment variable, e.g. docker run -e SPARK_DRIVER_MEMORY=6g ...
SPARK_DRIVER_MEMORY = os.environ.get('SPARK_DRIVER_MEMORY', '4g')

# Building train/test from the raw reviews (runs once, when MODEL_DATA_PATH has no train/test set)
RAW_SAMPLE_SIZE = 700_000   # reviews to keep, stratified by file and rating; None keeps all
RANDOM_SEED = 42            # same sample and split on every build
RAW_READ_WORKERS = None     # processes parsing the raw lines; None uses every CPU core



# Print
FEEDBACK_LOOP_CONTINUE_PRINT = """Press 'y' to correct these errors, then validate again (another round):
    1. swapped values
    2. corrupt sampling
    3. encoding
    4. imputation
    5. label
"""

FEEDBACK_LOOP_STOP_PRINT = """Press 'n' to finish: run the final clean-up below once, then stop.
These steps drop rows and replace names, so they run only at the end
(in round 1, the corrections above run first as well):
    1. data pruning
    2. convert strings to identifier
    3. noise
    4. remove fake reviews
"""
