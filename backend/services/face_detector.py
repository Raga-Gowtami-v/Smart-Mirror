# Backend logic to capture image from camera, analyze face shape, skintone, and skintype
import cv2
import os
from . import morphology
from . import skintone_analyzer
from . import skintype_analyzer

def capture_and_analyze(output_path='captured_face.jpg'):
	"""
	Captures an image from the user's camera, saves it, and runs all analyzers.
	Returns a dictionary with all analysis results.
	"""
	result = {"face_shape": None, "skintone": None, "skintype": None}
	try:
		cap = cv2.VideoCapture(0)
		if not cap.isOpened():
			result["error"] = "Cannot access camera"
			return result

		ret, frame = cap.read()
		cap.release()
		if not ret:
			result["error"] = "Failed to capture image"
			return result

		cv2.imwrite(output_path, frame)

		# Morphology analysis (face shape)
		try:
			result["face_shape"] = morphology.analyze_face_shape_from_image(output_path)
		except Exception as e:
			result["face_shape"] = f"Error: {e}"

		# Skintone analysis
		try:
			result["skintone"] = skintone_analyzer.analyze_skintone_from_image(output_path)
		except Exception as e:
			result["skintone"] = f"Error: {e}"

		# Skintype analysis
		try:
			result["skintype"] = skintype_analyzer.analyze_skintype_from_image(output_path)
		except Exception as e:
			result["skintype"] = f"Error: {e}"

	except Exception as e:
		result["error"] = f"Unexpected error: {e}"
	finally:
		# Optionally, remove the image after processing
		if os.path.exists(output_path):
			try:
				os.remove(output_path)
			except Exception:
				pass
	return result
