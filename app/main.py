import warnings

from tasks import ErrorGenerator, DataValidator, ErrorCorrector
from utils.file import File
from constants.const import PROCESSED_DATA_PATH, FEEDBACK_LOOP_STOP_PRINT, FEEDBACK_LOOP_CONTINUE_PRINT

class Pipeline:
    def __init__(self):
        self.error_generator = ErrorGenerator()
        self.data_validator = DataValidator()
        self.error_corrector = ErrorCorrector()

        # ignore FutureWarning
        warnings.simplefilter(action='ignore', category=FutureWarning)

    def prepare_data(self):
        if not File.model_data_exists():  # build the train/test set once, from the raw reviews
            print('No train/test set yet: building it from the raw reviews...')
            File.split_n_store_train_test_data(File.read_all_raw_reviews())

        train_set, test_set = File.read_files()  # reading train, test set
        data = self.error_generator.execute(train_set)
        File.df_write_to_csv(df=data, folder_path=PROCESSED_DATA_PATH, file_name=f'init_error_data.csv')

        corrupted_test_data = self.error_generator.execute(test_set)
        File.df_write_to_csv(df=corrupted_test_data, folder_path=PROCESSED_DATA_PATH,
                            file_name=f'corrupted_test_data.csv')
        
        return data

    def continue_pipeline(self, validation_output):
        print('Data Validation Output', validation_output)
    
        print(FEEDBACK_LOOP_CONTINUE_PRINT)
        print(FEEDBACK_LOOP_STOP_PRINT)
        while True:  # ask again on anything else, so a stray Enter does not end the pipeline
            user_input = input("Press 'y' (another round) or 'n' (finish): ").strip().lower()
            if user_input in ('y', 'n'):
                return user_input == 'y'
            print("Please type 'y' or 'n'.")
        
    def feedback_loop(self, data):
        iteration = 0
        is_stop = False

        while data is not None and is_stop is False:
            iteration += 1
            print(f"Running iteration: {iteration}")
            validation_output = self.data_validator.execute(data=data)

            File.write(content=validation_output, folder_path=PROCESSED_DATA_PATH,
                    file_name=f'validation_output_{iteration}.json')
            self.data_validator.visualize(validation_output, iteration=iteration)

            # for evaluation simplicity we ran a loop with human check
            if self.continue_pipeline(validation_output):
                data = self.error_corrector.execute(data)
            else:
                if iteration == 1:
                    data = self.error_corrector.execute(data)
                data = self.error_corrector.execute_once(data) # run once before stopping
                is_stop = True
        
            File.df_write_to_csv(df=data, folder_path=PROCESSED_DATA_PATH, file_name=f'corrected_data_{iteration}.csv')

        print(f"Finished iteration: {iteration}. Ending program")

        return data
            
    def run(self):
        try:
            data = self.prepare_data()

            corrected_data = self.feedback_loop(data)

            return corrected_data
        except Exception as e:
            print('Error run pipeline', e)
        finally:
            self.data_validator.stop_spark()

    def validate_data_quality(self, corrected_data):
        try:
            self.data_validator.init_spark()
            validation_output = self.data_validator.execute(data=corrected_data)

            File.write(content=validation_output, folder_path=PROCESSED_DATA_PATH,
                    file_name=f'data_quality.json')
            self.data_validator.visualize(validation_output)
        except Exception as e:
            print('Error validate data quality', e)
        finally:
            self.data_validator.stop_spark()
            del corrected_data


if __name__ == "__main__":
    pipeline = Pipeline()
    corrected_data = pipeline.run()
    pipeline.validate_data_quality(corrected_data)
