"""import cv2
import numpy as np
import os

# 🔴 CHANGE THIS PATH
project_path = r"Documents"

input_folder = os.path.join(project_path, "images")
output_folder = os.path.join(project_path, "output")

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

for filename in os.listdir(input_folder):

    if filename.lower().endswith((".jpg", ".png", ".jpeg", ".bmp")):

        print("Processing:", filename)

        image_path = os.path.join(input_folder, filename)
        img = cv2.imread(image_path)

        if img is None:
            print("Error reading image")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 1️⃣ Increase contrast (VERY IMPORTANT)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)

        # 2️⃣ Blur
        blur = cv2.GaussianBlur(enhanced, (5,5), 0)

        # 3️⃣ Detect dark voids
        _, mask = cv2.threshold(
            blur, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # 4️⃣ Remove large border noise
        kernel = np.ones((7,7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # 5️⃣ Highlight voids
        overlay = img.copy()
        overlay[mask == 255] = (0, 255, 0)

        output = cv2.addWeighted(overlay, 0.7, img, 0.3, 0)

        save_path = os.path.join(output_folder, filename)
        cv2.imwrite(save_path, output)

print("Done ✅ Check output folder.")"""


import cv2
import numpy as np
import os

# ==============================
# SETTINGS (YOU CAN ADJUST)
# ==============================

IMAGE_PATH = "images/img1.jpeg"   # change image name here
CLAHE_CLIP = 6.0                  # increase if voids not visible
MIN_AREA = 30                     # minimum void size
MAX_AREA = 1500                   # maximum void size
BLUR_KERNEL = 7                   # blur strength

# ==============================
# LOAD IMAGE
# ==============================

img = cv2.imread(IMAGE_PATH)

if img is None:
    print("Image not found. Check filename.")
    exit()

cv2.imshow("STEP 0 - Original", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ==============================
# STEP 1 - GRAYSCALE
# ==============================

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imshow("STEP 1 - Gray", gray)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ==============================
# STEP 2 - CONTRAST ENHANCEMENT
# ==============================

clahe = cv2.createCLAHE(
    clipLimit=CLAHE_CLIP,
    tileGridSize=(8,8)
)

enhanced = clahe.apply(gray)

cv2.imshow("STEP 2 - Contrast Enhanced", enhanced)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ==============================
# STEP 3 - GAUSSIAN BLUR
# ==============================

blur = cv2.GaussianBlur(
    enhanced,
    (BLUR_KERNEL, BLUR_KERNEL),
    0
)

cv2.imshow("STEP 3 - Blurred", blur)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ==============================
# STEP 4 - THRESHOLD (DARK DETECTION)
# ==============================

_, thresh = cv2.threshold(
    blur,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

cv2.imshow("STEP 4 - Threshold", thresh)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ==============================
# STEP 5 - MORPHOLOGY CLEANING
# ==============================

kernel = np.ones((5,5), np.uint8)

cleaned = cv2.morphologyEx(
    thresh,
    cv2.MORPH_OPEN,
    kernel
)

cv2.imshow("STEP 5 - Cleaned Mask", cleaned)
cv2.waitKey(0)
cv2.destroyAllWindows()

# ==============================
# STEP 6 - CONTOUR DETECTION
# ==============================

contours, _ = cv2.findContours(
    cleaned,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

output = img.copy()

print("Total contours found:", len(contours))

for cnt in contours:

    area = cv2.contourArea(cnt)

    print("Detected area:", area)

    if MIN_AREA < area < MAX_AREA:

        (x, y), radius = cv2.minEnclosingCircle(cnt)

        center = (int(x), int(y))
        radius = int(radius)

        cv2.circle(
            output,
            center,
            radius,
            (0, 255, 0),
            2
        )

cv2.imshow("STEP 6 - Final Void Detection", output)
cv2.waitKey(0)
cv2.destroyAllWindows()

print("PROCESS COMPLETE")
