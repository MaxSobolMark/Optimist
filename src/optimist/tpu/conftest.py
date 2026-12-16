"""The TPU tests run against the example lab (`local_profiles_example.py`), whatever `local_profiles.py` holds.

It is registered when pytest imports this file, before the tests in this directory are collected, since some of them
are parametrized over the registered users.
"""

from optimist.tpu import config
from optimist.tpu import local_profiles_example

config.load_profiles(local_profiles_example)
