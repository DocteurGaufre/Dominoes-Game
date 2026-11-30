import cv2
import numpy as np

def identify_half_pips(pips_coordinates, mid1, mid2):
    half1_pips = []
    half2_pips = []

    for pip in pips_coordinates:
        mid_vector_x = mid2[0] - mid1[0]
        mid_vector_y = mid2[1] - mid1[1]
        pip_vector_x = pip[0] - mid1[0]
        pip_vector_y = pip[1] - mid1[1]

        det = mid_vector_x * pip_vector_y - mid_vector_y * pip_vector_x

        if det > 0:
            half1_pips.append(pip)
        else:
            half2_pips.append(pip)

    return half1_pips, half2_pips

def middle_points(domino_cnt):
    # 1. Extract the bounding rectangle of the domino contour
    rect = cv2.minAreaRect(domino_cnt)
    box = cv2.boxPoints(rect)

    if np.linalg.norm(box[0] - box[1]) > np.linalg.norm(box[1] - box[2]):
        mid1 = ((box[0] + box[1]) / 2).astype(int)
        mid2 = ((box[2] + box[3]) / 2).astype(int)
    else:
        mid1 = ((box[1] + box[2]) / 2).astype(int)
        mid2 = ((box[3] + box[0]) / 2).astype(int)

    # Ensure mid1 is the left point and mid2 is the right point
    if (mid1[0] > mid2[0]) or (mid1[0] == mid2[0] and mid1[1] > mid2[1]):
        mid1, mid2 = mid2, mid1

    return mid1, mid2


def extract_pips_coordinates(pips_contours):
    pips_coordinates = []
    for cnt in pips_contours:
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            pips_coordinates.append((cx, cy))
    return pips_coordinates

def validate_pips(pips_contours, area):
    valid_pips = []
    for cnt in pips_contours:
        pip_area = cv2.contourArea(cnt)
        if not (0.004 * area <= pip_area <= 0.09 * area):
            continue

        # Circularity filter
        perim = cv2.arcLength(cnt, True)
        if perim == 0:
            continue
        circularity = 4 * np.pi * pip_area / (perim ** 2)
        if circularity >= 0.55:
            valid_pips.append(cnt)

    return valid_pips

def extract_pips(norm_gray, domino_cnt):
    # 1. Extract the bounding rectangle of the domino contour
    x, y, w, h = cv2.boundingRect(domino_cnt)
    roi_gray = norm_gray[y:y + h, x:x + w]

    # 2. Create a mask of the domino contour in the ROI
    # Convex hull to avoid the white border of the paper
    domino_mask = np.zeros((h, w), dtype=np.uint8)
    hull_shifted = cv2.convexHull(domino_cnt) - [x, y]
    cv2.drawContours(domino_mask, [hull_shifted], -1, 255, thickness=cv2.FILLED)

    # Erosion to remove the white border of the paper and keep only the domino
    k_erode = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    domino_mask = cv2.erode(domino_mask, k_erode, iterations=1)

    # 3. Check if the domino is a blank [0 | 0] by analyzing the pixel values inside the domino mask
    domino_pixels = roi_gray[domino_mask == 255]
    if domino_pixels.size > 0 and (int(domino_pixels.max()) - int(domino_pixels.min())) > 45:
        _, pips_binary = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        # Domino is a blank, return an empty list of pips
        pips_binary = np.zeros_like(roi_gray)

    # Clean the binary image to remove noise and small artifacts
    k_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    pips_binary = cv2.morphologyEx(pips_binary, cv2.MORPH_OPEN, k_clean)

    # 5. Mask : we keep only the pips inside the domino contour
    pips_inside = cv2.bitwise_and(pips_binary, domino_mask)

    # 6. Extract contours of the pips inside the domino
    pip_contours, _ = cv2.findContours(pips_inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Send the contours back to the original image coordinates
    pip_contours_global = [c + [x, y] for c in pip_contours]
    return pip_contours_global, pips_inside, (x, y)

def detect_dominoes_level1(image_bgr):
    output = image_bgr.copy()
    h_img, w_img = image_bgr.shape[:2]
    img_area = h_img * w_img

    # 1. Conversion in gray scale
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 2. Lighting correction in order to delete shadows
    # Une fermeture avec un noyau plus large que la largeur d'un domino
    # errase the black dominoes et keep only the shadow of the sheet
    small_gray = cv2.resize(gray, (w_img // 4, h_img // 4), interpolation=cv2.INTER_AREA)
    k_bg = max(25, (min(w_img // 4, h_img // 4) // 4) | 1)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    small_bg = cv2.morphologyEx(small_gray, cv2.MORPH_CLOSE, bg_kernel)
    background = cv2.resize(small_bg, (w_img, h_img), interpolation=cv2.INTER_LINEAR)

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

    detected_dominoes = []

    for cnt in contours:
        area = cv2.contourArea(cnt)

        # Filter 1 : Maximum and minimum area (ignore the dust)
        if area < 0.002 * img_area or area > 0.5 * img_area:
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

        if not (1.4 <= aspect_ratio <= 2.3):
            continue

        # Filter 3 : Rectitude (the contour fills its bounding rectangle well)
        rect_area = w * h
        extent = area / rect_area
        if extent < 0.72:
            continue

        domino_count += 1

        pip_contours, pips_mask, _ = extract_pips(norm, cnt)
        mid1, mid2 = middle_points(cnt)
        valid_pips = validate_pips(pip_contours, area)
        half1_pips, half2_pips = identify_half_pips(extract_pips_coordinates(valid_pips), mid1, mid2)

        # 4. Recup the four corners of the rectangle
        box = cv2.boxPoints(rect)
        box_int = np.int32(np.round(box))

        v1 = len(half1_pips)
        v2 = len(half2_pips)
        is_double = v1 == v2

        detected_dominoes.append({
            "box": box_int,
            "center": (int(cx), int(cy)),
            "mid1": mid1,
            "mid2": mid2,
            "v1": v1,
            "v2": v2,
            "is_double": is_double,
            "points": v1 + v2,
            "pips": valid_pips,
        })

    return output, binary, detected_dominoes


cap = cv2.VideoCapture(0)
ret, frame0 = cap.read()

# --- Image example ---
img = cv2.imread("dominos.jpg")
if img is None:
    raise FileNotFoundError("Impossible to load 'dominos.jpg'.")

# --- Image from webcam ---
while True:
    ret, frame1 = cap.read()
    if not ret:
        break

    result, mask, detected_dominoes = detect_dominoes_level1(frame1)

    for domino in detected_dominoes:
        box = domino["box"]
        cv2.drawContours(result, [box], 0, (0, 255, 0), 2)
        cv2.drawContours(result, domino["pips"], -1, (0, 255, 255), -1)
        cv2.line(result, tuple(domino["mid1"]), tuple(domino["mid2"]), (0, 0, 255), 2)
        cv2.circle(result, domino["center"], 4, (255, 0, 0), -1)
        cv2.putText(
            result,
            f"{domino['v1']} | {domino['v2']}",
            (domino["center"][0] - 30, domino["center"][1] + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

    total_dominoes = len(detected_dominoes)
    toal_points = sum(domino["points"] for domino in detected_dominoes)
    total_doubles = sum(1 for domino in detected_dominoes if domino["is_double"])
    cv2.putText(
        result,
        f"Total dominoes: {total_dominoes}, Total points: {toal_points}, Total doubles: {total_doubles}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )

    cv2.imshow("Binary mask", mask)
    cv2.imshow("Detected dominoes", result)

    if (cv2.waitKey(5) & 0xFF) == 27:
        break

cap.release()
cv2.destroyAllWindows()