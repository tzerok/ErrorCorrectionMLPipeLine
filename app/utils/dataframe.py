import pandas as pd

class Dataframe:
    @staticmethod
    def get_datatype(column):
        new_column = column.dropna()
        numeric_column = pd.to_numeric(new_column, errors='coerce')

        types = []
        if numeric_column.notna().any():
            types.append('number')
        if numeric_column.isna().any():
            types.append('str')

        return types
    
    @staticmethod
    def merge_df(base_df, to_merge_df):
        df = pd.concat([base_df, to_merge_df])
        df = df[~df.index.duplicated(keep='last')]  # if there are duplicate rows just take last modification
        return df
    
    @staticmethod
    def cast_all_to_string(df):
        for column in df.columns:
            df[column] = df[column].astype(str)
        return df
    
    @staticmethod
    def is_empty(df):
        return df is None or df.empty
    
    @staticmethod
    def convert_nan_to_none(df):
        for column in df.columns:
            df[column] = df[column].apply(lambda x: None if pd.isna(x) else x)
        return df
    