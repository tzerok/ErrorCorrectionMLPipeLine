import csv
import json
import os
import ast
import pandas as pd
from constants.const import (ERROR_DATA_PATH, RAW_DATA_PATH, MODEL_DATA_PATH, RAW_SAMPLE_SIZE, RANDOM_SEED,
                             RAW_READ_WORKERS)
from utils.raw_reviews import RawReviews
from utils.time import Time
from utils.dataframe import Dataframe
from sklearn.model_selection import train_test_split

class File:
    @staticmethod
    def read_jsonl(file):
        try:
            with open(file, 'r') as f:
                for line in f:
                    try:
                        yield json.loads(line.strip())
                    except json.JSONDecodeError:
                        yield ast.literal_eval(line.strip())
        except Exception as e:
            print('Error read file', e)

    @staticmethod
    def write(content=None, folder_path=ERROR_DATA_PATH, file_name='error_data.csv'):
        try:
            if content is None:
                return
            os.makedirs(folder_path, exist_ok=True)
            filepath = os.path.join(folder_path, file_name)
            with open(filepath, 'w', encoding="utf-8") as file:
                json.dump(content, file, indent=4, ensure_ascii=False, default=str)
        except Exception as e:
            print('Error write error data to file', e)

    @staticmethod
    def df_write_to_csv(df, folder_path=ERROR_DATA_PATH, file_name='error_data.csv'):
        try:
            if Dataframe.is_empty(df):
                return
            os.makedirs(folder_path, exist_ok=True)
            df.to_csv(os.path.join(folder_path, file_name), index=False, encoding="utf-8")
        except Exception as e:
            print('Error write error data to file', e)

    @staticmethod
    @Time.timing
    def read_all_raw_reviews(sample_size=RAW_SAMPLE_SIZE, seed=RANDOM_SEED, workers=RAW_READ_WORKERS):
        """
        Read the raw reviews in RAW_DATA_PATH (Beer/ and Amazon/ folders), keeping `sample_size` of them,
        stratified by file and rating (None keeps all). See utils/raw_reviews.py.
        """
        return RawReviews(RAW_DATA_PATH, workers=workers).read(sample_size=sample_size, seed=seed)

    @staticmethod
    def model_data_exists():
        return all(os.path.exists(os.path.join(MODEL_DATA_PATH, name)) for name in ('train.csv.gz', 'test.csv.gz'))

    @staticmethod
    @Time.timing
    def split_n_store_train_test_data(df, seed=RANDOM_SEED):
        os.makedirs(MODEL_DATA_PATH, exist_ok=True)
        train_set, test_set = train_test_split(df, test_size=0.25, stratify=df['rating'], random_state=seed)
        train_set.to_csv(MODEL_DATA_PATH+"train.csv.gz", compression='gzip', quoting=csv.QUOTE_NONE, escapechar="\\", index=False)
        test_set.to_csv(MODEL_DATA_PATH+"test.csv.gz", compression='gzip', quoting=csv.QUOTE_NONE, escapechar="\\", index=False)
        print(f'Stored {len(train_set):,} train and {len(test_set):,} test reviews in {MODEL_DATA_PATH}')

    @staticmethod
    def read_files():
        try:
            train_set = pd.read_csv(MODEL_DATA_PATH+"train.csv.gz", quoting=csv.QUOTE_NONE, escapechar="\\", compression='gzip')
            test_set = pd.read_csv(MODEL_DATA_PATH+"test.csv.gz", quoting=csv.QUOTE_NONE, escapechar="\\", compression='gzip')
            return train_set, test_set
        except Exception as e:
            print("Error read files: {}".format(e))

    @staticmethod
    def read_csv_to_df(folder_path, file_name):
        try:
            data = pd.read_csv(os.path.join(folder_path, file_name), quoting=csv.QUOTE_NONE, escapechar="\\")
            return data
        except Exception as e:
            print("Error read csv file to df", e)