import concurrent.futures

class Parallel:
    @staticmethod
    def process(function, params, is_multiple_params = False):
        with concurrent.futures.ThreadPoolExecutor() as executor:
            if is_multiple_params:
                results = list(executor.map(lambda args: function(*args), params))
            else:
                results = list(executor.map(function, params))
        return results
    
    @staticmethod
    def process_tasks(tasks):
        def execute_task(task):
            func = task[0]
            args = task[1]

            return func(*args)

        with concurrent.futures.ThreadPoolExecutor() as executor:
            results = list(executor.map(execute_task, tasks))

        return results