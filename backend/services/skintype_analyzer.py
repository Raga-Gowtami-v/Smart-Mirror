# Stub for skintype analysis from image file

def analyze_skintype_from_image(image_path):
	import cv2
	import numpy as np
	image = cv2.imread(image_path)
	if image is None:
		return "No image found"
	face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
	gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
	faces = face_cascade.detectMultiScale(gray, 1.3, 5)
	if len(faces) == 0:
		return "No face detected"
	x, y, w, h = faces[0]
	forehead_y1 = y + int(h * 0.1)
	forehead_y2 = y + int(h * 0.25)
	forehead_x1 = x + int(w * 0.3)
	forehead_x2 = x + int(w * 0.7)
	forehead_roi = image[forehead_y1:forehead_y2, forehead_x1:forehead_x2]
	if forehead_roi.size == 0:
		return "No forehead region found"
	mean = np.mean(forehead_roi)
	# Simple heuristic: higher mean = oilier, lower = drier
	if mean > 170:
		return "Oily"
	elif mean > 120:
		return "Normal"
	else:
		return "Dry"
