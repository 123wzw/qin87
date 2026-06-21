import sys
import pytest

sys.path.insert(0, ".")
exit(pytest.main(["tests", "-v"]))
