"""Install the packages listed in `requirements.txt`.

    python install_requirements.py
"""

import subprocess
import sys
from pathlib import Path

requirements = Path(__file__).with_name("requirements.txt")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(requirements)])