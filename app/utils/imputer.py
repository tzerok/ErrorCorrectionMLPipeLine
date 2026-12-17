from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
import pandas as pd

class Imputer:
    @staticmethod
    def simple(data, strategy="mean", target_columns=None):
        column_transformer = ColumnTransformer(
            transformers=[
                ('simpleImputer', SimpleImputer(strategy=strategy), target_columns)
            ],
            remainder='passthrough'
        )

        pipeline = Pipeline([
            ('column_transform', column_transformer)
        ])

        data_transformed = pipeline.fit_transform(data)

        transformed_df = pd.DataFrame(data_transformed)
        return transformed_df
    
    @staticmethod
    def knn(data, n_neighbors=5, weights='uniform', target_columns=None):
        column_transformer = ColumnTransformer(
            transformers=[
                ('knnImputer', KNNImputer(n_neighbors=n_neighbors, weights=weights), target_columns)
            ],
            remainder='passthrough'
        )

        pipeline = Pipeline([
            ('column_transform', column_transformer)
        ])

        data_transformed = pipeline.fit_transform(data)

        transformed_df = pd.DataFrame(data_transformed)
        return transformed_df

