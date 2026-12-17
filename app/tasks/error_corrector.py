import numpy as np
import joblib

from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances

# from utils.imputer import Imputer
from utils.time import Time
from utils.string import String
from utils.parallel import Parallel
from utils.correction_helper import CorrectionHelper
from utils.dataframe import Dataframe

from constants.const import LABEL_CORRECTION_MODEL_PATH

class ErrorCorrector:
    def __init__(self):
        pass

    @Time.timing
    def data_pruning(self, dataframe):
        print("Starting data pruning...")

        try:
            if Dataframe.is_empty(dataframe):
                return dataframe

            original_count = len(dataframe)

            # Remove empty or null reviews
            dataframe = dataframe.dropna(subset=['product_id', 'review_text', 'rating', 'category'])
            removed_null = original_count - len(dataframe)
            print(f"Removed {removed_null} rows with null values. Remaining rows: {len(dataframe)}")

            # Remove reviews that are too short and long (e.g., less than 3 words)
            original_count = len(dataframe)
            dataframe = dataframe[dataframe['review_text'].apply(lambda x: len(str(x).split()) >= 3)]
            removed_short = original_count - len(dataframe)
            print(f"Removed {removed_short} short reviews. Remaining rows: {len(dataframe)}")

            # Normalize reviews (e.g., lowercase and strip extra spaces)
            dataframe['review_text'] = dataframe['review_text'].apply(lambda x: str(x).strip().lower())
            print("Normalized review text.")

            original_count = len(dataframe)
            dataframe = dataframe.drop_duplicates(subset=['review_text'])
            removed_duplicates = original_count - len(dataframe)
            print(f"Removed {removed_duplicates} duplicate reviews. Remaining rows: {len(dataframe)}")

            print("Data pruning completed.")
            return dataframe
        except Exception as e:
            print('Error pruning ', e)

    @Time.timing
    def encoding_correction(self, df):
        """
        Corrects common encoding issues in text columns of the dataframe
        """
        print("Starting encoding correction...")
        try:
            # Only process string/object columns
            text_columns = df.select_dtypes(include=['object']).columns
            
            for column in text_columns:
                df[column] = df[column].apply(String.normalize_text_encoding)
                
            print("Encoding correction completed.")
        except Exception as e:
            print('Error encode correction', e)
        finally:
            return df

    @Time.timing
    def imputation(self, data):
        """
            Fill missing values: will test again when generate_missing_values is available
        """
        try:
            if Dataframe.is_empty(data):
                return data
            
            data = data.dropna(subset=['rating']) # rating is label (important column), if we fill missing values, the data can have many noises

            data['review_text'] = data['review_text'].fillna('').astype(str)
            # data['product_id'] = data['product_id'].fillna('').astype(str)
            # data['category'] = data['category'].fillna('').astype(str)

            # data = data.dropna() # if we Error fill in missing values, we should drop rows to avoid noises
        except Exception as e:
            print('Error impute data', e)
        finally:
            return data

    @Time.timing
    def remove_noise(self, df):
        #language detection
        try:
            if Dataframe.is_empty(df):
                return df
            
            if "reviews" in df.columns:
                df = df[df["reviews"].apply(String.is_english)]
        except Exception as e:
            print('Error remove noise ', e)
        finally:
            return df

    @Time.timing
    def strings_to_identifier(self, df):
        '''
        Create identifier based on string values for category and product_ids
        :param df: dataframe to correct
        :return: string value converted to 10 char alphanumeric identifier
        '''
        try:
            if Dataframe.is_empty(df):
                return df
            df['category'] = df['category'].apply(lambda x: String.encode_to_identifier(x) if x is not None and isinstance(x, str) else x)
            df['product_id'] = df['product_id'].apply(lambda x: String.encode_to_identifier(x) if x is not None and isinstance(x, str) else x)
        except Exception as e:
            print('String to identifier Error be converted ', e)
        finally:
            return df

    @Time.timing
    def correct_swapped_values(self, df):
        '''
        Correct Swapped Values through checking type mismatch for different type in rating, if not check for text mismatch
        reviews with other col or categorical cols mismatch
        :param df: dataframe to correct
        :return: corrected dataframe
        '''
        mismatch_col_val_count_dict = CorrectionHelper.get_nr_of_mismatch_in_cols(df)
        try:
            if mismatch_col_val_count_dict['rating'] != 0:     # type mismatch = rating is mixed with one of the columns
                df = CorrectionHelper.fix_dtype_mismatch(df)
            else:  # otherwise text mixup check and fix
                df = CorrectionHelper.check_exchanged_reviews(df)
                df = CorrectionHelper.check_cat_product_id_mismatch(df, ['product_id', 'category'])
        except Exception as e:
            print('Error correcting swapped values', e)
        finally:
            return df

    @Time.timing
    def correct_corrupt_sampling(self, df, correlated_cols_lst):
        '''
        Correcting dataframe with missing values in correlated_cols_lst through mapping created
        :param df: dataframe to correct
        :param correlated_cols_lst: In our case correlated columns were product_id, category cols
        :return: corrected dataframe
        '''
        try:
            result = CorrectionHelper.create_bookkeeper_for_cat_product_id(df, correlated_cols_lst)
            if result is not None:
                mapping, col_with_nan, col_without_nan, is_corrupted = result
                if is_corrupted is True:
                    # fill missing values with mapping created
                    df[col_with_nan] = df[col_with_nan].fillna(df[col_without_nan].map(mapping))

                    # no mapping, just assign product_id=category as they are closely correlated
                    df[col_with_nan] = df[col_with_nan].fillna(df[col_without_nan])
                else:
                    pass
            # print("showing corrected sampling", df)
            return df
        except Exception as e:
            print('Error Correcting corrupt sampling ', e)

    @Time.timing
    def label_correction(self, dataframe, model_path="label_correction_model.pkl"):
        """
        Correct labels in the 'rating' column using a pretrained model.

        Args:
            dataframe (pd.DataFrame): The DataFrame with the 'review_text' column and missing or altered 'rating'.
            model_path (str): The file path of the pretrained model.

        Returns:
            pd.DataFrame: The DataFrame with corrected labels.
        """
        print("Starting label correction...")

        # Preprocess Data
        dataframe['review_text'] = dataframe['review_text'].fillna("").str.lower().str.strip()
        valid_labels = {1, 2, 3, 4, 5}
        dataframe.loc[~dataframe['rating'].isin(valid_labels), 'rating'] = np.nan


        missing_labels_count = dataframe['rating'].isna().sum()
        print(f"Detected {missing_labels_count} missing labels (NaN).")

        # Just return dataframe if there are no missing labels
        if missing_labels_count <= 0:
            return dataframe

        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(dataframe['review_text'])

        # Clustering for altered label detection
        num_clusters = 5
        kmeans = KMeans(n_clusters=num_clusters, random_state=42)
        dataframe['cluster'] = kmeans.fit_predict(tfidf_matrix)

        # Detect altered labels within clusters
        altered_indices = []
        for cluster_id in range(num_clusters):
            cluster_data = dataframe[dataframe['cluster'] == cluster_id]
            cluster_mode_label = cluster_data['rating'].mode()
            if not cluster_mode_label.empty:
                cluster_mode_label = cluster_mode_label.iloc[0]
                mode_percentage = (cluster_data['rating'] == cluster_mode_label).sum() / len(cluster_data)
                if mode_percentage >= 0.7:  # Confidence threshold
                    altered_indices.extend(cluster_data[cluster_data['rating'] != cluster_mode_label].index)

        print(f"Detected {len(altered_indices)} potentially altered labels.")


        print(f"Loading pretrained model from: {model_path}...")
        pipeline = joblib.load(model_path)
        print("Pretrained model loaded.")

        # Predict Missing and Altered Labels
        print("Predicting missing and altered labels...")
        # Include rows with NaN and altered labels for prediction
        test_data = dataframe[dataframe['rating'].isna() | dataframe.index.isin(altered_indices)]
        print(f"Found {len(test_data)} rows for prediction (including {len(altered_indices)} altered labels and {missing_labels_count} missing labels).")

        # Predict labels using the pretrained model
        X_test = test_data['review_text']
        predicted_labels = pipeline.predict(X_test)

        # Update the DataFrame with predictions
        dataframe.loc[test_data.index, 'rating'] = predicted_labels
        print(f"Corrected {len(test_data)} labels (including {len(altered_indices)} altered labels and {missing_labels_count} missing labels).")

        # remove unnecessary col
        dataframe.drop(['cluster'], axis=1, inplace=True)
        dataframe['rating'].astype(int)

        print("Label correction completed.")
        return dataframe

    @Time.timing
    def remove_fake_reviews(self, data):
        try:
            if Dataframe.is_empty(data):
                return data
            
            vectorizer = CountVectorizer(stop_words='english')
            matrix = vectorizer.fit_transform(data['review_text'])

            def apply_dbscan_on_batch(batch_data):
                try:
                    dist_matrix = pairwise_distances(batch_data, metric="cosine", n_jobs=-1)
                    dbscan = DBSCAN(eps=0.8, min_samples=10, metric='precomputed')
                    return dbscan.fit_predict(dist_matrix)
                except Exception as e:
                    print("Error apply dbscan on batch", e)

            batch_size = 2000
            batches = [matrix[i:i + batch_size] for i in range(0, matrix.shape[0], batch_size)]

            clusters_per_batch = Parallel.process(apply_dbscan_on_batch, batches)

            data['cluster'] = [cluster for sublist in clusters_per_batch for cluster in sublist]
            cleaned_data = data[data['cluster'] != -1]
            dirty_data = data[data['cluster'] == -1]

            # data_filtered = data[(data['cluster'] == -1) & (data['rating'] <= 5)]
            # File.write(
            #     filepath='./datasets/error/debug.json',
            #     content=data.loc[data_filtered.index, 'review_text'].tolist()
            # )

            cleaned_data = cleaned_data.drop(columns=['cluster'])
            
            dirty_data_count = 0 if Dataframe.is_empty(dirty_data) else len(dirty_data)
            print(f'Remove {dirty_data_count} fake reviews')

            return cleaned_data
        except Exception as e:
            print('Error remove fake reviews', e)
            return data
        
    def execute_once(self, data):
        try:
            print("Running - Error Correction (once)...")
            # pruning, dropping, covert string to identifier at the last only if it cannot be fixed

            data = self.data_pruning(data)
            data = self.strings_to_identifier(data)  # correct the string names of category, product ids to encoded id
            data = self.remove_noise(data)
            data = self.remove_fake_reviews(data)

            return data
        except Exception as e:
            print('Error correct error - once', e)


    def execute(self, data):
        try:
            print("Running - Error Correction...")
            # order matters, if swapped value needs to be called it should be used before other correction
            data = self.correct_swapped_values(data)
            data = self.correct_corrupt_sampling(data, ['product_id', 'category'])
            data = self.encoding_correction(data)
            data = self.imputation(data)
            data = self.label_correction(data, model_path=LABEL_CORRECTION_MODEL_PATH)
                
            return data
        except Exception as e:
            print('Error correct error', e)
