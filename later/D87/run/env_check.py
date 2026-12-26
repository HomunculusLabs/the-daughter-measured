import sys, sysconfig, importlib.util
print(sys.executable, sys.version, sysconfig.get_config_var('SOABI'))
print(sys.path)
for lib in ['numpy','torch','safetensors']:
    print(lib, importlib.util.find_spec(lib))
