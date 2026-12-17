from faker import Faker
import faker_commerce

import random
import numpy as np

import pandas as pd
from pandas.api.types import is_numeric_dtype
from pandas.api.types import is_string_dtype

from utils.file import File
from utils.time import Time

from utils.dataframe import Dataframe
from utils.parallel import Parallel

class ErrorGenerator:
    def __init__(self):
        self.faker = Faker()
        self.faker.add_provider(faker_commerce.Provider)

    def generate_noise_data(self, percentage_noise, df):
        try:
            numb_rows_total = len(df)
            #percentage_noise:x=100:numb_rows_total
            number_noisy_rows = int(percentage_noise*numb_rows_total/100)

            for column in df.columns:
                index_of_noise = np.random.choice(df.index, number_noisy_rows, replace=False)
                #https://pandas.pydata.org/docs/reference/api/pandas.api.types.is_numeric_dtype.html
                #https://pandas.pydata.org/docs/reference/api/pandas.api.types.is_string_dtype.html
                if is_numeric_dtype(df[column]):
                    #Numeric data noise-----------------
                    #Gaussian
                    #generate the amount of noise
                    gaussian_noise = np.random.normal(0,1, number_noisy_rows)
                    df.loc[index_of_noise, column ] += gaussian_noise

                #do we want same row with noise on multiple columns or we want to spread more the noise?
                if is_string_dtype(df[column]):
                    #String data noise-----------------
                    #delete characters
                    for element in index_of_noise:
                        original = df.at[element, column]
                        if(len(original)>3):
                            index1_to_remove = np.random.randint(0, len(original)-1)
                            removed = original[:index1_to_remove] + original[index1_to_remove+1:]
                            df.at[element, column] = removed
            return df
        except Exception as e:
            print('Error generate noise data', e)

    @Time.timing
    def generate_missing_values(self, df):
        try:
            # Total number of rows in the DataFrame
            numb_rows_total = len(df)

            # Random fraction of rows to affect (between 10% and 30%)
            frac_of_perturb = random.uniform(0.1, 0.3)  # Random float between 0.1 and 0.3

            # Calculate the number of rows to affect
            number_of_rows_to_affect = int(frac_of_perturb * numb_rows_total)

            # Randomly select row indices to perturb
            index_to_nan = np.random.choice(df.index, number_of_rows_to_affect, replace=False)

            # Set 'review_text' to NaN for the selected rows
            df.loc[index_to_nan, 'review_text'] = np.nan

            # Return the perturbed rows for debugging or further analysis
            return df.loc[index_to_nan]
        except Exception as e:
            print('Error generating missing values:', e)

    @Time.timing
    def generate_fake_reviews(self, n=10000):
        try:
            reviews = []
            for _ in range(n):
                rating = random.randint(1, 5)
                review_text = self.faker.text(max_nb_chars=200)
                name = self.faker.ecommerce_name()
                category = self.faker.ecommerce_category()
                reviews.append({
                    'product_id': name,
                    'category': category,
                    'review_text': review_text,
                    'rating': rating
                })
            return pd.DataFrame(reviews)
        except Exception as e:
            print('Error generate fake reviews', e)

    @Time.timing
    def generate_encoding_errors(self, df, fraction=0.2):
        """
        Corrupt text encoding for a fraction of reviews and return only corrupted rows
        """
        try:
            indices = df.sample(frac=fraction).index
            corrupted = df.loc[indices].copy()

            encodings = ['utf-8', 'latin1', 'ascii']
            for idx in indices:
                text = corrupted.at[idx, 'review_text']
                try:
                    corrupted_text = text.encode(random.choice(encodings)).decode(random.choice(encodings), errors='replace')
                    corrupted.at[idx, 'review_text'] = corrupted_text
                except Exception:
                    pass
            return corrupted
        except Exception as e:
            print('Error generate encoding errors', e)

    @Time.timing
    def generate_swapped_values(self, df):
        """
            Randomly select a column name to perturb, random select fraction of corruption 0.1 to 0.4 as having too high will be
            impossible to correct. Implementation without Jenga framework as it was slower with our dataset
            :returns : dataframe rows with swapped values of the designated column.
        """
        try:
            target_col_header1 = df.columns[random.randint(0, len(df.columns) - 1)]
            remaining_columns = [col for col in df.columns if col != target_col_header1]
            target_col_header2 = remaining_columns[random.randint(0, len(df.columns) - 1)]

            nr_of_values_perturb = random.randint(100, int(len(df)/1000))  # min 100 to 1/1000 of rows perturb
            perturb_indices = np.random.permutation(df.index)[:nr_of_values_perturb]
            if df.loc[perturb_indices, [target_col_header2, target_col_header1]].values is not None:
                df.loc[perturb_indices, [target_col_header1, target_col_header2]] = df.loc[perturb_indices, [target_col_header2, target_col_header1]].values
            return df.iloc[perturb_indices]
        except Exception as e:
            print("Swapping error ", e)

    @Time.timing
    def generate_corrupted_sampling(self, df):
        """
            Product id and category columns dependent, corrupt either one values at random by altering string.
            (ii) of corruption sampling from the Jenga paper.
            Corruption sampling (i) from Jenga paper is not used as other method is handling such error generation and
            (iii) is not used as corruption is not at random.
            :raises keyError: if the column name does not match 'category' or 'product_id'
            :returns : dataframe rows with corrupted values in the designated column.
        """
        try:
            column_to_corrupt = ['category', 'product_id']
            to_perturb_col_header = column_to_corrupt[random.randint(0, 1)]
            nr_of_values_perturb = random.randint(100, int(len(df)/100))  # min 100 to 1/100 of rows perturb

            if to_perturb_col_header not in df.columns:
                raise Exception('Column name does not match "{}"'.format(to_perturb_col_header))
            else:
                perturb_indices = np.random.permutation(df.index)[:nr_of_values_perturb]
                df.loc[perturb_indices, [to_perturb_col_header]] = np.nan  # corrupt by removing the value
            return df.iloc[perturb_indices]
        except Exception as e:
            print('Error generate corrupted sampling', e)

    @Time.timing
    def corrupt_label(self, df):
        """
        Corrupts the 'rating' column in three ways:
        1. Sets 1% of the labels to NaN.
        2. Sets 1% of the labels to random invalid text or data.
        3. Adds noise to the valid 'rating' labels (1, 2, 3, 4, 5).

        Args:
            df (pd.DataFrame): Input dataframe with a 'rating' column.

        Returns:
            pd.DataFrame: A dataframe with corrupted 'rating' column.
        """
        try:
            num_rows = len(df)

            # Step 1: Set 1% of labels to NaN
            num_nan = max(1, int(0.01 * num_rows))  # At least 1 row to corrupt
            nan_indices = pd.Index(np.random.choice(df.index, num_nan, replace=False)) if num_nan > 0 else pd.Index([])
            print(f"Step 1: Set {len(nan_indices)} rows to NaN.")
            # Step 2: Set 1% of labels to random invalid text or data
            num_invalid = max(1, int(0.01 * num_rows))
            invalid_indices = pd.Index(
                np.random.choice(df.index.difference(nan_indices), num_invalid, replace=False)
            ) if num_invalid > 0 else pd.Index([])

            # Corrupt the ratings for NaN and invalid indices
            if not nan_indices.empty:
                df.loc[nan_indices, 'rating'] = np.nan

            if not invalid_indices.empty:
                random_invalid_data = ['INVALID', 'TEXT', 'ERROR', 'N/A', '???']
                df.loc[invalid_indices, 'rating'] = np.random.choice(random_invalid_data, len(invalid_indices))
            print(f"Step 2: Set {len(invalid_indices)} rows to random invalid text/data.")

            # Step 3: Add noise to numeric ratings (1, 2, 3, 4, 5)
            # Exclude rows already corrupted in steps 1 and 2
            valid_indices = df.index.difference(nan_indices.union(invalid_indices))
            num_noisy = max(1, int(0.01 * num_rows))
            noisy_indices = pd.Index(np.random.choice(valid_indices, num_noisy, replace=False)) if num_noisy > 0 else pd.Index([])

            for idx in noisy_indices:
                current_rating = df.at[idx, 'rating']
                if pd.notna(current_rating) and isinstance(current_rating, (int, float)):  # Ensure valid numeric
                    possible_ratings = [r for r in [1, 2, 3, 4, 5] if r != current_rating]
                    df.at[idx, 'rating'] = random.choice(possible_ratings)
            print(f"Step 3: Added noise to {len(noisy_indices)} numeric ratings.")
            return df
        except Exception as e:
            print('Error corrupt label', e)

    @Time.timing
    def execute(self, data):
        try:
            print("Running - Error Generation...")

            error_data_df = pd.DataFrame(columns=['product_id', 'rating', 'review_text', 'category'])

            tasks = [
                (self.generate_fake_reviews, []),
                (self.corrupt_label, [data.copy()]),
                (self.generate_corrupted_sampling, [data.copy()]),
                (self.generate_encoding_errors, [data.copy()]),
                (self.generate_missing_values, [data.copy()]),
                (self.generate_swapped_values, [data.copy()])
            ]

            results = Parallel.process_tasks(tasks)
            for result in results:
                error_data_df = Dataframe.merge_df(error_data_df, result)

            File.df_write_to_csv(df=error_data_df)
            return Dataframe.merge_df(data, error_data_df).sort_index()
        except Exception as e:
            print('Error generate error - once', e)
        finally:
            if data is not None:
                del data
            if error_data_df is not None:
                del error_data_df

