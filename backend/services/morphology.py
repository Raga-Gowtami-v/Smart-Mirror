import importlib
import math
import cv2


FACE_SHAPES = {
	"oval": "Oval",
	"round": "Round",
	"square": "Square",
	"heart": "Heart (or Inverted Triangle)",
	"diamond": "Diamond",
	"oblong": "Oblong (or Long)",
	"triangle": "Triangle (or Pear)",
}


def _distance(p1, p2):
	return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


def _extract_face_metrics(landmarks):
	forehead_center = landmarks[10]
	chin = landmarks[152]
	left_cheek = landmarks[234]
	right_cheek = landmarks[454]
	left_jaw = landmarks[172]
	right_jaw = landmarks[397]
	left_forehead = landmarks[103]
	right_forehead = landmarks[332]

	face_length = _distance(forehead_center, chin)
	cheekbone_width = _distance(left_cheek, right_cheek)
	jaw_width = _distance(left_jaw, right_jaw)
	forehead_width = _distance(left_forehead, right_forehead)

	if cheekbone_width <= 0:
		return None

	return {
		"length_ratio": face_length / cheekbone_width,
		"jaw_to_cheek": jaw_width / cheekbone_width,
		"forehead_to_cheek": forehead_width / cheekbone_width,
	}


def _classify_from_landmarks(landmarks):
	metrics = _extract_face_metrics(landmarks)
	if metrics is None:
		return "Unknown"

	lr = metrics["length_ratio"]
	jc = metrics["jaw_to_cheek"]
	fc = metrics["forehead_to_cheek"]

	scores = {
		FACE_SHAPES["oval"]: 0,
		FACE_SHAPES["round"]: 0,
		FACE_SHAPES["square"]: 0,
		FACE_SHAPES["heart"]: 0,
		FACE_SHAPES["diamond"]: 0,
		FACE_SHAPES["oblong"]: 0,
		FACE_SHAPES["triangle"]: 0,
	}

	if lr >= 1.66:
		scores[FACE_SHAPES["oblong"]] += 5
	elif lr >= 1.52:
		scores[FACE_SHAPES["oval"]] += 4
	elif lr >= 1.36:
		scores[FACE_SHAPES["oval"]] += 3
		scores[FACE_SHAPES["round"]] += 2
	elif lr >= 1.22:
		scores[FACE_SHAPES["round"]] += 4
	else:
		scores[FACE_SHAPES["round"]] += 3

	if 1.28 <= lr <= 1.50 and jc >= 0.97 and 0.90 <= fc <= 1.02:
		scores[FACE_SHAPES["square"]] += 5
	elif 1.25 <= lr <= 1.52 and jc >= 0.94 and 0.88 <= fc <= 1.00:
		scores[FACE_SHAPES["square"]] += 2

	if fc >= 0.95 and jc <= 0.88:
		scores[FACE_SHAPES["heart"]] += 4
	elif fc >= 0.92 and jc <= 0.90:
		scores[FACE_SHAPES["heart"]] += 2

	if fc <= 0.86 and jc >= 0.95:
		scores[FACE_SHAPES["triangle"]] += 4
	elif fc <= 0.89 and jc >= 0.92:
		scores[FACE_SHAPES["triangle"]] += 2

	if fc <= 0.89 and jc <= 0.89 and 1.28 <= lr <= 1.56:
		scores[FACE_SHAPES["diamond"]] += 4
	elif fc <= 0.91 and jc <= 0.91:
		scores[FACE_SHAPES["diamond"]] += 2

	if 1.20 <= lr <= 1.45 and abs(jc - 1.0) <= 0.08 and abs(fc - 1.0) <= 0.10:
		scores[FACE_SHAPES["round"]] += 2

	if 1.45 <= lr <= 1.62 and 0.86 <= jc <= 0.95 and 0.88 <= fc <= 0.96:
		scores[FACE_SHAPES["oval"]] += 2

	if lr > 1.55 or fc < 0.88 or jc < 0.90:
		scores[FACE_SHAPES["square"]] -= 2

	sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
	best_shape, best_score = sorted_scores[0]
	second_shape, second_score = sorted_scores[1]

	if best_score <= 0:
		return FACE_SHAPES["oval"]

	if best_shape == FACE_SHAPES["square"] and best_score - second_score <= 1:
		return second_shape

	return best_shape


def _classify_opencv_fallback(image):
	gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
	face_cascade = cv2.CascadeClassifier(
		cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
	)
	faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

	if len(faces) == 0:
		return None

	_, _, width, height = faces[0]
	if width <= 0:
		return None

	ratio = height / width
	if ratio >= 1.62:
		return FACE_SHAPES["oblong"]
	if ratio >= 1.47:
		return FACE_SHAPES["oval"]
	if ratio >= 1.22:
		return FACE_SHAPES["round"]
	return FACE_SHAPES["oval"]


def _load_face_mesh_module():
	module = None
	try:
		module = importlib.import_module("mediapipe.python.solutions.face_mesh")
	except Exception:
		try:
			module = importlib.import_module("mediapipe.solutions.face_mesh")
		except Exception:
			module = None
	return module


def detect_face_shape(image_path):
	result = {"success": False, "face_shape": None, "error": None}
	image = cv2.imread(image_path)
	if image is None:
		result["error"] = "Could not read image"
		return result

	face_shape = None
	face_mesh_module = _load_face_mesh_module()

	if face_mesh_module is not None:
		try:
			rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
			with face_mesh_module.FaceMesh(
				static_image_mode=True,
				max_num_faces=1,
				refine_landmarks=True,
			) as face_mesh_model:
				mesh_result = face_mesh_model.process(rgb_image)
			if mesh_result.multi_face_landmarks:
				landmarks = mesh_result.multi_face_landmarks[0].landmark
				face_shape = _classify_from_landmarks(landmarks)
		except Exception:
			face_shape = None

	if face_shape is None:
		face_shape = _classify_opencv_fallback(image)

	if face_shape is None:
		result["error"] = "No face detected"
	else:
		result["success"] = True
		result["face_shape"] = face_shape

	return result


def analyze_face_shape_from_image(image_path):
	result = detect_face_shape(image_path)
	if result["success"]:
		return result["face_shape"]
	return result["error"] or "Unknown"


if __name__ == "__main__":
	import sys

	if len(sys.argv) != 2:
		print("Usage: python morphology.py image.jpg")
	else:
		print(detect_face_shape(sys.argv[1]))
