
# Utility to analyze skintone from an image file
def analyze_skintone_from_image(image_path):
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
    cheek_x1 = x + int(w * 0.6)
    cheek_y1 = y + int(h * 0.5)
    cheek_x2 = x + int(w * 0.9)
    cheek_y2 = y + int(h * 0.8)
    cheek_roi = image[cheek_y1:cheek_y2, cheek_x1:cheek_x2]
    if cheek_roi.size == 0:
        return "No cheek region found"
    lab = cv2.cvtColor(cheek_roi, cv2.COLOR_BGR2LAB)
    L_channel, A_channel, B_channel = cv2.split(lab)
    L_channel = cv2.equalizeHist(L_channel)
    lab_normalized = cv2.merge((L_channel, A_channel, B_channel))
    avg_lab = np.mean(lab_normalized.reshape(-1, 3), axis=0)
    L = float(avg_lab[0])
    A = float(avg_lab[1])
    B = float(avg_lab[2])
    # Skin Tone Classification
    if L > 160:
        tone = "Fair"
    elif L > 110:
        tone = "Medium"
    else:
        tone = "Dark"
    # Undertone Classification
    if abs(A - B) < 5:
        undertone = "Neutral"
    elif B > A:
        undertone = "Warm"
    else:
        undertone = "Cool"
    return {
        "L": L,
        "A": A,
        "B": B,
        "tone": tone,
        "undertone": undertone
    }

# Optional: Standalone test block
if __name__ == "__main__":
    import cv2
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot access camera")
        exit()
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("Failed to capture image")
        exit()
    temp_path = "temp_skintone.jpg"
    cv2.imwrite(temp_path, frame)
    result = analyze_skintone_from_image(temp_path)
    print(result)
    import os
    if os.path.exists(temp_path):
        os.remove(temp_path)