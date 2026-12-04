import cv2
import numpy as np

from recognition.face_features import FaceFeatureDetector


detector = FaceFeatureDetector()


def get_vector(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not load: {image_path}")
        return None

    landmarks = detector.detect_landmarks(image)

    if landmarks is None:
        print(f"No face detected: {image_path}")
        return None

    return detector.extract_landmark_vector(landmarks)


def compare(vector1, vector2):

    return np.linalg.norm(vector1 - vector2)


# ------------------------------------------
# YOUR IMAGES
# ------------------------------------------

my_images = [
    "test_face1.jpg",
    "test_face2.jpg",
    "test_face3.jpg",
    "test_face4.jpg"
]


# ------------------------------------------
# UNKNOWN IMAGES
# ------------------------------------------

unknown_images = [
    "unknown_face.jpg",
    "unknown_face2.jpg",
    "unknown_face3.jpg"
]


# ------------------------------------------
# LOAD VECTORS
# ------------------------------------------

my_vectors = {}

for image in my_images:

    vector = get_vector(image)

    if vector is not None:
        my_vectors[image] = vector


unknown_vectors = {}

for image in unknown_images:

    vector = get_vector(image)

    if vector is not None:
        unknown_vectors[image] = vector


# ------------------------------------------
# YOU vs YOU
# ------------------------------------------

print("\n")
print("=" * 70)
print("LANDMARK VECTOR: YOU vs YOU")
print("=" * 70)

you_you_scores = []

images = list(my_vectors.keys())

for i in range(len(images)):

    for j in range(i + 1, len(images)):

        image1 = images[i]
        image2 = images[j]

        score = compare(
            my_vectors[image1],
            my_vectors[image2]
        )

        you_you_scores.append(score)

        print(
            f"{image1:20s} vs "
            f"{image2:20s} → "
            f"{score:.4f}"
        )


# ------------------------------------------
# YOU vs UNKNOWN
# ------------------------------------------

print("\n")
print("=" * 70)
print("LANDMARK VECTOR: YOU vs UNKNOWN")
print("=" * 70)

you_unknown_scores = []

for my_image, my_vector in my_vectors.items():

    for unknown_image, unknown_vector in unknown_vectors.items():

        score = compare(
            my_vector,
            unknown_vector
        )

        you_unknown_scores.append(score)

        print(
            f"{my_image:20s} vs "
            f"{unknown_image:20s} → "
            f"{score:.4f}"
        )


# ------------------------------------------
# FINAL RESULTS
# ------------------------------------------

print("\n")
print("=" * 70)
print("FINAL RESULTS")
print("=" * 70)


you_you_average = (
    sum(you_you_scores) /
    len(you_you_scores)
)

you_unknown_average = (
    sum(you_unknown_scores) /
    len(you_unknown_scores)
)


print(
    f"\nAverage YOU vs YOU      : "
    f"{you_you_average:.4f}"
)

print(
    f"Average YOU vs UNKNOWN  : "
    f"{you_unknown_average:.4f}"
)


print("\n")


if you_unknown_average > you_you_average:

    print(
        "Unknown faces have a larger "
        "landmark distance."
    )

else:

    print(
        "The landmark distances overlap."
    )