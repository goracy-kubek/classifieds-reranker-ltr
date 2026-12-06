from datetime import datetime
from functools import wraps

def log_step(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = datetime.now()
        print(f'{func.__name__} | start {start:%H:%M:%S}', flush=True)
        result = func(*args, **kwargs)
        end = datetime.now()
        print(f'{func.__name__} | end   {end:%H:%M:%S} | {end - start}', flush=True)
        return result
    return wrapper