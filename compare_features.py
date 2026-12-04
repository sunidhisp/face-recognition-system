import cv2
from recognition.face_features import FaceFeatureDetector


detector = FaceFeatureDetector()


def get_features(image_path):

    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not load: {image_path}")
        return None

    landmarks = detector.detect_landmarks(image)

    if landmarks is None:
        print(f"No face detected: {image_path}")
        return None

    return detector.extract_features(landmarks)


def compare(features1, features2):

    differences = []

    for feature_name in features1:

        difference = abs(
            features1[feature_name] -
            features2[feature_name]
        )

        differences.append(difference)

    return sum(differences) / len(differences)


# ------------------------------------------
# IMAGE FILES
# ------------------------------------------

my_images = [
    "test_face1.jpg",
    "test_face2.jpg",
    "test_face3.jpg",
    "test_face4.jpg"
]

unknown_images = [
    "unknown_face.jpg",
    "unknown_face2.jpg",
    "unknown_face3.jpg"
]


# ------------------------------------------
# LOAD FEATURES
# ------------------------------------------

my_features = {}

for image in my_images:

    features = get_features(image)

    if features is not None:
        my_features[image] = features


unknown_features = {}

for image in unknown_images:

    features = get_features(image)

    if features is not None:
        unknown_features[image] = features


# ------------------------------------------
# YOU vs YOU
# ------------------------------------------

print("\n")
print("=" * 70)
print("YOU vs YOU")
print("=" * 70)

you_you_scores = []

for i in range(len(my_features)):

    images = list(my_features.keys())

    for j in range(i + 1, len(images)):

        image1 = images[i]
        image2 = images[j]

        score = compare(
            my_features[image1],
            my_features[image2]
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
print("YOU vs UNKNOWN")
print("=" * 70)

you_unknown_scores = []

for my_image, my_feature in my_features.items():

    for unknown_image, unknown_feature in unknown_features.items():

        score = compare(
            my_feature,
            unknown_feature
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


if you_you_scores:

    you_you_average = (
        sum(you_you_scores) /
        len(you_you_scores)
    )

    print(
        f"\nAverage YOU vs YOU      : "
        f"{you_you_average:.4f}"
    )

else:

    you_you_average = None
    print("\nNot enough images for YOU vs YOU.")


if you_unknown_scores:

    you_unknown_average = (
        sum(you_unknown_scores) /
        len(you_unknown_scores)
    )

    print(
        f"Average YOU vs UNKNOWN  : "
        f"{you_unknown_average:.4f}"
    )

else:

    you_unknown_average = None
    print("\nNot enough unknown images.")


# ------------------------------------------
# INTERPRETATION
# ------------------------------------------

if (
    you_you_average is not None
    and you_unknown_average is not None
):

    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)

    if you_unknown_average > you_you_average:

        difference = (
            you_unknown_average -
            you_you_average
        )

        print(
            "\nUnknown faces are farther away "
            "from your facial feature profile."
        )

        print(
            f"Separation: {difference:.4f}"
        )

    else:

        print(
            "\nThe feature measurements overlap "
            "too much between you and the unknown faces."
        )