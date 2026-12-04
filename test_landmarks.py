import cv2
from recognition.face_features import FaceFeatureDetector


image = cv2.imread("test_face.jpg")

if image is None:
    print("Could not load image.")
    exit()


detector = FaceFeatureDetector()


# Detect landmarks
landmarks = detector.detect_landmarks(image)

if landmarks is None:
    print("No face detected.")
    exit()


print("Face detected!")
print("Number of landmarks:", len(landmarks))


# Extract features
features = detector.extract_features(landmarks)


if features is None:
    print("Could not extract facial features.")
    exit()


print("\nFacial Features:")
print("------------------------")

for name, value in features.items():
    print(f"{name:20s}: {value:.4f}")


# Draw landmarks
output = detector.draw_landmarks(
    image,
    landmarks
)


cv2.imwrite(
    "landmarks_result.jpg",
    output
)


print("\nSaved as landmarks_result.jpg")