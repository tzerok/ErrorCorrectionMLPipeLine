import pandas as pd
from utils.dataframe import Dataframe

class CorrectionHelper:

    @staticmethod
    def get_nr_of_mismatch_in_cols(df):
        '''
        helper function to get number of mismatches in columns
        :param df: dataframe to correct
        :return: dictionary of counted rows with type mismatch in all columns
        '''
        expected_types = {'product_id': str, 'category': str, 'rating': int, 'review_text': str}

        # dataframe of masking mismatched types
        type_df = pd.DataFrame({col: df[col].apply(lambda x: isinstance(x, expected_type)) for col, expected_type in expected_types.items()})

        mismatch_counts = (~type_df).sum().to_dict() # get the number of mismatched rows for each column
        print('type mismatch counts ', mismatch_counts)
        return mismatch_counts


    @staticmethod
    def create_bookkeeper_for_cat_product_id(df, correlated_cols_lst):
        '''
        Creates bookkeeing mapping of product id and category
        :param df: dataframe to correct
        :param correlated_cols_lst: correlated columns in list
        :return: dictionary of mapping, corrupted col name, non corrupted col name, boolean to return whethere there was corruption
        '''
        try:
            if df.columns[df.isna().any()] is not None:
                col_with_nan_lst = list(set(df.columns[df.isna().any()].tolist()) & set(correlated_cols_lst))
                col_without_nan_lst = list(set(correlated_cols_lst).difference(set(col_with_nan_lst)))

                if col_with_nan_lst and col_without_nan_lst:
                    col_with_nan = col_with_nan_lst[0]
                    col_without_nan = col_without_nan_lst[0]
                    # bookkeeping of matches from categories & product_ids
                    mapping = dict(zip(df[col_without_nan].dropna(), df[col_with_nan].dropna()))
                    return mapping, col_with_nan, col_without_nan, True
            else:
                return None, None, None, False
        except Exception as e:
            print('Error with bookkeeper', e)

    @staticmethod
    def fix_dtype_mismatch(df):
        '''
        Check type mismatch between rating and other text columns and make masking of rows with type mismatch to swap the values.
        :param df: dataframe to correct
        :return: corrected dataframe
        '''
        cols_to_check = ['product_id', 'category', 'review_text']
        rating_is_str = df['rating'].apply(lambda x: isinstance(x, str))  # mask which rows are string in rating

        for col in cols_to_check:
            col_is_int = df[col].apply(lambda x: isinstance(x, int))  # mask which rows are int in checking column
            mask_str_int_col_match = rating_is_str & col_is_int

            df.loc[mask_str_int_col_match, ['rating', col]] = df.loc[mask_str_int_col_match, [col, 'rating']].values
        return df

    @staticmethod
    def check_exchanged_reviews(df):
        '''
         product id and category shouldn't have more than 10 tokens as TFDV showed avg str length of category 14 and product_id 26
         while most of the values were less than 10 tokens, also thought about using spacy to process
         the similiarity score to compare with all text column values and match the one with the highest to swap
         but it will lead to longer computation time for a not solid output, thus kept it simple
        :param df: dataframe to correct
        :return df: outputs swapped value review text to review_text
        '''
        if not Dataframe.is_empty(df):
            for prob_col in ['product_id', 'category']:
                idx = df.index[df[prob_col].apply(lambda x: len(str(x).split()) > 10)]
                df.loc[idx, [prob_col, 'review_text']] = df.loc[idx, ['review_text', prob_col]].values
        return df

    @staticmethod
    def check_cat_product_id_mismatch(df, correlated_list):
        '''
        Use the bookkeeping method created above to check and swap
        :param df: corrupted dataframe
        :param correlated_list: correlated columns in list (category, product_id)
        :return: dataframe
        '''
        mapping, col_to_check, col_to_set = CorrectionHelper.create_bookkeeper_for_cat_product_id(df, correlated_list)

        # set value of col by checking the mapping of column getting checked and the other column value mapped to it
        df[col_to_set] = df[col_to_set].where((df[col_to_set] == df[col_to_check].map(mapping)), df[col_to_check].map(mapping))
        return df
