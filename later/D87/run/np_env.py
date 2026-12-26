"""The project venv is working but NumPy isn't in its site-packages.
Use the local, already unpacked cp312 NumPy wheel read-only, no installs.
"""
import sys
sys.dont_write_bytecode = True
try:
    import numpy as np
except ModuleNotFoundError as e:
    if e.name != 'numpy':
        raise
    sys.path.append('~/.cache/uv/archive-v0/7TJG-v8aCu3xJpYh')
    try:
        import numpy as np
    finally:
        sys.path.pop()
if __name__ == '__main__':
    import runpy
    print('numpy', np.__version__, np.__file__)
    runpy.run_path('blind.py', run_name='__main__')
