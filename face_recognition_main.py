import cv2
import face_recognition
import os

print("🚀 Facial Recognition System Initializing...")

KNOWN_DIR = "known_faces"
TEST_DIR = "test_images"

known_faces = []
known_names = []

print("🧠 Loading known faces...")
for filename in os.listdir(KNOWN_DIR):
    if filename.endswith((".jpg", ".png", ".jpeg")):
        image = face_recognition.load_image_file(os.path.join(KNOWN_DIR, filename))
        encoding = face_recognition.face_encodings(image)[0]
        known_faces.append(encoding)
        known_names.append(os.path.splitext(filename)[0])
print(f"✅ Loaded {len(known_faces)} known face(s): {known_names}")

for filename in os.listdir(TEST_DIR):
    if filename.endswith((".jpg", ".png", ".jpeg")):
        image = face_recognition.load_image_file(os.path.join(TEST_DIR, filename))
        locations = face_recognition.face_locations(image)
        encodings = face_recognition.face_encodings(image, locations)
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        for face_encoding, face_location in zip(encodings, locations):
            matches = face_recognition.compare_faces(known_faces, face_encoding, tolerance=0.6)
            name = "Unknown"
            if True in matches:
                match_index = matches.index(True)
                name = known_names[match_index]

            top, right, bottom, left = face_location
            cv2.rectangle(image_bgr, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(image_bgr, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.imshow(f"Test Image - {filename}", image_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

print("\n🎥 Starting Webcam Face Recognition... (Press Q to quit)")
video_capture = cv2.VideoCapture(0)

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("⚠️ Unable to access camera.")
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small = small_frame[:, :, ::-1]

    face_locations = face_recognition.face_locations(rgb_small)
    face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

    for face_encoding, face_location in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_faces, face_encoding)
        name = "Unknown"

        if True in matches:
            match_index = matches.index(True)
            name = known_names[match_index]

        top, right, bottom, left = face_location
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Facial Recognition (Press Q to Quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
print("✅ Recognition session ended.")
