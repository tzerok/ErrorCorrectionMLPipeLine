from time import time

class Time():
    @staticmethod
    def timing(func):
        def wrapper(*args, **kwargs):
            start = time()
            result = func(*args, **kwargs)
            end = time()
            print(f"{func.__name__} took {end - start:.2f} seconds")
            return result
        return wrapper