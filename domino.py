import cv2
import numpy as np

def detect_dominoes_level1(image_bgr):
    output = image_bgr.copy()
    h_img, w_img = image_bgr.shape[:2]
    img_area = h_img * w_img

    # 1. Conversion in gray scale
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 2. Lighting correction in order to delete shadows
    # Une fermeture avec un noyau plus large que la largeur d'un domino
    # errase the black dominoes et keep only the shadow of the sheet
    k_bg = max(51, (min(h_img, w_img) // 8) | 1)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, bg_kernel)

    # Normalisation : the paper becomes white whithout the shadows
    norm = cv2.divide(gray, background, scale=255)
    blur = cv2.GaussianBlur(norm, (5, 5), 0)

    # 3. Binarisation on the corrected image
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Cleaning 
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # 4. Extraction and dominoes filtrage
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    domino_count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Filter 1 : Maximum and minimum area (ignore the dust)
        if area < 0.005 * img_area or area > 0.5 * img_area:
            continue

        # Create an rectangle around the contour
        rect = cv2.minAreaRect(cnt)
        (cx, cy), (w, h), angle = rect

        if w == 0 or h == 0:
            continue

        # Filter 2 : Ratio length / width near 2:1
        long_side = max(w, h)
        short_side = min(w, h)
        aspect_ratio = long_side / short_side

        if not (1.7 <= aspect_ratio <= 2.3):
            continue

        # Filter 3 : Rectitude (the contour fills its bounding rectangle well)
        rect_area = w * h
        extent = area / rect_area
        if extent < 0.75:
            continue

        domino_count += 1

        # 4. Recup the four corners of the rectangle
        box = cv2.boxPoints(rect)
        box_int = np.int32(np.round(box))
        cv2.drawContours(output, [box_int], 0, (0, 255, 0), 2)

    cv2.putText(
        output,
        f"Detected dominoes : {domino_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 200, 0),
        2,
    )

    return output, binary


# --- Image example ---
img = cv2.imread("images/dominos.jpg")
if img is None:
    raise FileNotFoundError("Impossible to load 'dominos.jpg'.")

result, mask = detect_dominoes_level1(img)

cv2.imshow("Binary maksk", mask)
cv2.imshow("Detected rectangles", result)
cv2.waitKey(0)
cv2.destroyAllWindows()