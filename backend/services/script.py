
# Fix sys.path for script execution
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from services.face_detector import capture_and_analyze
result = capture_and_analyze()
print(result)