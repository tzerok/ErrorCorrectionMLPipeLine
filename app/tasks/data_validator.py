from constants.schemas import review_schema, review_features
from constants.const import PROCESSED_DATA_PATH, SPARK_DRIVER_MEMORY

import os
import gc
import pandas as pd
from collections import defaultdict

import pydeequ
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pydeequ.checks import Check, CheckLevel
from pydeequ.verification import VerificationSuite, VerificationResult
from pyspark.sql.types import StructType, StructField, StringType

from utils.dataframe import Dataframe
from utils.chart import Chart

class DataValidator:
    def __init__(self):
        self.init_spark()

    def init_spark(self):
        # Spark keeps the whole review set in its Java process: the default 1g heap runs out on large data
        self.spark = SparkSession.builder.appName("Data Validator") \
            .config("spark.driver.memory", SPARK_DRIVER_MEMORY) \
            .config("spark.jars.packages", pydeequ.deequ_maven_coord) \
            .config("spark.jars.excludes", pydeequ.f2j_maven_coord) \
            .getOrCreate()
        self.check = Check(self.spark, CheckLevel.Warning, "Review Schema Validation")

    def stop_spark(self):
        if self.spark:
            try:
                status_tracker = self.spark.sparkContext.statusTracker()
                active_jobs = status_tracker.getActiveStageIds()
                
                if not active_jobs:
                    self.spark.catalog.clearCache()
                    self.spark.sparkContext.cancelAllJobs()
                    self.spark.sparkContext._gateway.close()
                    self.spark.stop()
            except Exception as e:
                print('Error stop spark', e)
            finally:
                self.spark = None

    def deequ_validation_check(self, data):
        try:
            data = Dataframe.convert_nan_to_none(data.copy())

            data.iteritems = data.items
            schema = StructType([
                StructField("rating", StringType(), True),
                StructField("review_text", StringType(), True),
                StructField("product_id", StringType(), True),
                StructField("category", StringType(), True)
            ])

            spark_df = self.spark.createDataFrame(data, schema)
            spark_df = spark_df.repartition(20)
            
            self.check.isComplete("product_id") \
                        .isComplete("category") \
                        .isComplete("review_text") \
                        .isComplete("rating")

            verification_result = VerificationSuite(self.spark).onData(spark_df).addCheck(self.check).run()

            metrics_json = VerificationResult.successMetricsAsJson(self.spark, verification_result)

            return metrics_json
        except Exception as e:
            print('Error validate data using deequ', e)
        finally:
            if 'spark_df' in locals():
                spark_df.unpersist()
                del spark_df
                gc.collect()
    
    def visualize(self, validation_output, iteration=None):
        try:
            if not validation_output:
                return
            
            metrics_json = validation_output['deequ_check']
            statistics_check = validation_output['statistics_check']

            if iteration is None:
                iteration = 'data_quality'
            
            Chart.visualize_deequ_output(metrics_json, filepath=os.path.join(PROCESSED_DATA_PATH, f'deequ_check_{iteration}.png'))
            Chart.visualize_statistic_output(statistics_check, filepath=os.path.join(PROCESSED_DATA_PATH, f'statistics_check_{iteration}.png'))
                
        except Exception as e:
            print('Error visualize data validation', e)

    def compute_data_statistics(self, data, features):
        statistics = None
        try:
            statistics = data.describe().to_dict()

            for feature in features:
                if feature not in statistics:
                    statistics[feature] = {}

            if 'review_text' in data.columns:
                min_word_count = data['review_text'].apply(lambda x: len(str(x).split())).min()
                duplicate_count = data.duplicated(subset=['review_text']).sum()
                statistics['review_text']['min_length'] = min_word_count
                statistics['review_text']['duplicates'] = duplicate_count

            if 'rating' in data.columns:
                data_type = Dataframe.get_datatype(data['rating'])
                statistics['rating']['data_type'] = data_type

                rating = pd.to_numeric(data['rating'], errors='coerce')
                statistics['rating']['min'] = rating.min()
                statistics['rating']['max'] = rating.max()

            if 'category' in data.columns:
                category_counts = data['category'].value_counts()
                statistics['category']['min_freq'] = category_counts.min()
                statistics['category']['max_freq'] = category_counts.max()

            if 'product_id' in data.columns:
                product_id_counts = data['product_id'].value_counts()
                statistics['product_id']['min_freq'] = product_id_counts.min()
                statistics['product_id']['max_freq'] = product_id_counts.max()

        except Exception as e:
            print('Error compute data statistics', e)
        finally:
            return statistics
    
    def compare_data_statistics(self, data_statistics, schema):
        try:
            anomalies = defaultdict(lambda: defaultdict(bool))

            if 'review_text' in data_statistics and 'review_text' in schema:
                anomalies['review_text']['exceed_min_length'] = bool(data_statistics['review_text']['min_length'] >= 3)
                anomalies['review_text']['duplicated'] = bool(data_statistics['review_text']['duplicates'] == 0)

            if 'rating' in data_statistics and 'rating' in schema:
                anomalies['rating']['data_type'] = bool(data_statistics['rating']['data_type'] == schema['rating']['type'])
                anomalies['rating']['greater_than_0'] = bool(data_statistics['rating']['min'] >= schema['rating']['range'][0])
                anomalies['rating']['smaller_than_6'] = bool(data_statistics['rating']['min'] <= schema['rating']['range'][1])

            if 'category' in data_statistics and 'category' in schema:
                min_freq = data_statistics['category']['min_freq']
                anomalies['category']['less_frequent'] = bool(min_freq < schema['category']['min_freq'])

            if 'product_id' in data_statistics and 'product_id' in schema:
                min_freq = data_statistics['product_id']['min_freq']
                anomalies['product_id']['less_frequent'] = bool(min_freq < schema['product_id']['min_freq'])
            
            return anomalies
        except Exception as e:
            print('Error compare data statistics', e)

    def execute(self, data):
        try:
            print("Running - Data Validation...")
            deequ_check = self.deequ_validation_check(data)
            data_statistics = self.compute_data_statistics(data, features=review_features)
            statistics_check = self.compare_data_statistics(data_statistics=data_statistics, schema=review_schema)

            return {
                'deequ_check': deequ_check,
                'statistics_check': statistics_check
            }
        except Exception as e:
            print('Error validate data', e)
            self.stop_spark()
