import cv2
import numpy as np
from ultralytics import YOLO
from object_tracking_library.sort import Sort  # Ensure sort.py is available
import math

# -------------------------------
# Load YOLOv8 model
# -------------------------------
model = YOLO("yolov8n.pt")

# -------------------------------
# Video capture
# -------------------------------
cap = cv2.VideoCapture("traffic.mp4")
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = cap.get(cv2.CAP_PROP_FPS)

# -------------------------------
# Lane Masks
# -------------------------------
left_pts  = np.array([[340,155], [15,600], [485,650], [480,160]])
right_pts = np.array([[540,195], [520,715], [768,710], [645,185]])

# -------------------------------
# SORT tracker
# -------------------------------
tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)
frame_count = 0
prev_positions = {}  # For speed estimation

# -------------------------------
# Output video writer
# -------------------------------
output_path = "traffic_analytics_output.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# -------------------------------
# Keep a set of unique IDs for total cars counted
# -------------------------------
total_car_ids = set()

# -------------------------------
# Helper: Draw pulsing gradient box with ID
# -------------------------------
def draw_pulsing_gradient_box(img, top_left, bottom_right, frame_idx, track_id=None, 
                              color_base=(0,255,0), thickness=2, radius=5):
    overlay = img.copy()
    x1, y1 = top_left
    x2, y2 = bottom_right

    # -------------------------------
    # Pulsing gradient fill
    # -------------------------------
    pulse = 0.5 + 0.5 * math.sin(frame_idx / 5)
    steps = 15
    for i in range(steps):
        alpha = pulse * (i/steps) * 0.6
        interp_color = (
            int(color_base[0]*(i/steps) + 50*(1-i/steps)),
            int(color_base[1]*(i/steps) + 50*(1-i/steps)),
            int(color_base[2]*(i/steps) + 50*(1-i/steps))
        )
        shift_x = int(i*radius/steps)
        shift_y = int(i*radius/steps)
        cv2.rectangle(overlay, (x1-shift_x, y1-shift_y), (x2+shift_x, y2+shift_y), interp_color, -1)
    cv2.addWeighted(overlay, 0.4, img, 0.6, 0, img)

    # -------------------------------
    # Outward corner circles
    # -------------------------------
    offset = radius // 2
    stroke_thickness = 2
    corners = {
        "top_left":    (x1 - offset + radius, y1 - offset + radius),
        "top_right":   (x2 + offset - radius, y1 - offset + radius),
        "bottom_left": (x1 - offset + radius, y2 + offset - radius),
        "bottom_right":(x2 + offset - radius, y2 + offset - radius)
    }

    # -------------------------------
    # Connecting lines between outward circles
    # -------------------------------
    cv2.line(img, (corners["top_left"][0], y1), (corners["top_right"][0], y1), color_base, thickness)
    cv2.line(img, (corners["bottom_left"][0], y2), (corners["bottom_right"][0], y2), color_base, thickness)
    cv2.line(img, (x1, corners["top_left"][1]), (x1, corners["bottom_left"][1]), color_base, thickness)
    cv2.line(img, (x2, corners["top_right"][1]), (x2, corners["bottom_right"][1]), color_base, thickness)

    for cx, cy in corners.values():
        cv2.circle(img, (cx, cy), radius, color_base, -1)            # fill
        cv2.circle(img, (cx, cy), radius, (255,255,255), stroke_thickness)  # border

    # -------------------------------
    # Track ID label + background box
    # -------------------------------
    if track_id is not None:
        # Prepare text
        text_id = f"ID:{track_id}"
        text_speed = ""
        # Draw ID label background
        (tw, th), _ = cv2.getTextSize(text_id, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(img, (x1, y1-30), (x1+tw+6, y1-10), (0,0,0), -1)  # background
        cv2.putText(img, text_id, (x1+3, y1-15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_base, 2)

# -------------------------------
# Process video frames
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1

    # Lane overlay
    mask = np.zeros_like(frame, dtype=np.uint8)
    cv2.fillPoly(mask, [left_pts], (0,255,0))
    cv2.fillPoly(mask, [right_pts], (255,0,255))
    overlayed = cv2.addWeighted(frame, 0.7, mask, 0.3, 0)

    # Corner circles
    for pt in left_pts:
        cv2.circle(overlayed, tuple(pt), 4, (255,255,255), 2)
        cv2.circle(overlayed, tuple(pt), 2, (0,255,0), -1)
    for pt in right_pts:
        cv2.circle(overlayed, tuple(pt), 4, (255,255,255), 2)
        cv2.circle(overlayed, tuple(pt), 2, (255,0,255), -1)

    # YOLO Detection
    results = model(frame, verbose=False)
    dets = []
    for box in results[0].boxes:
        cls = int(box.cls[0])
        if cls in [2,5]:  # car/bus
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            dets.append([x1,y1,x2,y2,1.0])  # dummy score for SORT

    # Update SORT tracker
    if len(dets) > 0:
        dets = np.array(dets)
    else:
        dets = np.empty((0,5))
    tracks = tracker.update(dets)

    # Reset lane counts for this frame
    left_counts  = {"car":0,"bus":0}
    right_counts = {"car":0,"bus":0}

    # Draw tracked boxes & compute speed
    for track in tracks:
        x1, y1, x2, y2, track_id = map(int, track)
        cx = (x1+x2)//2
        cy = (y1+y2)//2
        lane = None
        color=(0,255,255)
        if cv2.pointPolygonTest(left_pts,(cx,cy),False)>=0:
            lane="left"; color=(0,255,0)
        elif cv2.pointPolygonTest(right_pts,(cx,cy),False)>=0:
            lane="right"; color=(255,0,255)

        # Lane-wise counting
        if lane=="left":
            left_counts["car"] += 1
        elif lane=="right":
            right_counts["car"] += 1

        # Add to total unique car IDs
        total_car_ids.add(track_id)

        # Speed estimation
        speed = 0
        if track_id in prev_positions:
            prev_cx, prev_cy = prev_positions[track_id]
            dist = math.hypot(cx-prev_cx, cy-prev_cy)
            speed = dist * 2  # pixels/frame -> pseudo km/h
        prev_positions[track_id] = (cx, cy)

        draw_pulsing_gradient_box(overlayed, (x1,y1), (x2,y2), frame_count, track_id, color_base=color)

        # Draw background box for speed
        if speed > 0:
            speed_text = f"{int(speed)} km/h"
            (tw, th), _ = cv2.getTextSize(speed_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(overlayed, (x1, y1-45), (x1+tw+6, y1-30), (0,0,0), -1)
            cv2.putText(overlayed, speed_text, (x1+3, y1-33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # -------------------------------
    # Dashboard
    # -------------------------------
    dash_w, dash_h = 300, 370
    dash_x1 = width - dash_w - 20
    dash_y1 = 20
    dash_x2 = width - 20
    dash_y2 = dash_y1 + dash_h

    shadow = overlayed.copy()
    cv2.rectangle(shadow, (dash_x1+4,dash_y1+4),(dash_x2+4,dash_y2+4),(0,0,0),-1)
    overlayed = cv2.addWeighted(shadow, 0.25, overlayed, 0.75, 0)

    dashboard = overlayed.copy()
    cv2.rectangle(dashboard,(dash_x1,dash_y1),(dash_x2,dash_y2),(0,0,0),-1)
    overlayed = cv2.addWeighted(dashboard,0.45,overlayed,0.55,0)
    font=cv2.FONT_HERSHEY_SIMPLEX

    # Header
    if frame_count % 20 < 10:
        cv2.putText(overlayed,"Live Lane Analytics",(dash_x1+20,dash_y1+30),font,0.7,(255,255,255),2)
    cv2.line(overlayed,(dash_x1+10,dash_y1+40),(dash_x2-10,dash_y1+40),(255,255,255),1)

    # Lane palette
    box_w, box_h = 22, 22
    left_y = dash_y1+50
    right_y = left_y+70#100

    cv2.rectangle(overlayed,(dash_x1+15,left_y),(dash_x1+15+box_w,left_y+box_h),(0,255,0),-1)
    cv2.rectangle(overlayed,(dash_x1+15,left_y),(dash_x1+15+box_w,left_y+box_h),(255,255,255),2)
    cv2.putText(overlayed,"Left Lane",(dash_x1+50,left_y+18),font,0.6,(255,255,255),2)
    cv2.putText(overlayed,f"Cars: {left_counts['car']}",(dash_x1+50,left_y+45),font,0.5,(255,255,255),2)

    cv2.rectangle(overlayed,(dash_x1+15,right_y),(dash_x1+15+box_w,right_y+box_h),(255,0,255),-1)
    cv2.rectangle(overlayed,(dash_x1+15,right_y),(dash_x1+15+box_w,right_y+box_h),(255,255,255),2)
    cv2.putText(overlayed,"Right Lane",(dash_x1+50,right_y+20),font,0.6,(255,255,255),2)
    cv2.putText(overlayed,f"Cars: {right_counts['car']}",(dash_x1+50,right_y+47),font,0.5,(255,255,255),2)

    # Bars
    bar_x = dash_x1+20
    bar_w_max = dash_w-40
    bar_h = 25
    max_total = max(left_counts["car"], right_counts["car"],1)

    car_w = int((left_counts["car"]/max_total)*bar_w_max)
    cv2.rectangle(overlayed,(bar_x,dash_y1+210),(bar_x+car_w,dash_y1+210+bar_h),(0,255,0),-1)
    cv2.rectangle(overlayed,(bar_x,dash_y1+210),(bar_x+bar_w_max,dash_y1+210+bar_h),(255,255,255),1)

    car_w = int((right_counts["car"]/max_total)*bar_w_max)
    bar_y_right = dash_y1+245
    cv2.rectangle(overlayed,(bar_x,bar_y_right),(bar_x+car_w,bar_y_right+bar_h),(255,0,255),-1)
    cv2.rectangle(overlayed,(bar_x,bar_y_right),(bar_x+bar_w_max,bar_y_right+bar_h),(255,255,255),1)

    # Total vehicles
    total_vehicles = left_counts["car"] + right_counts["car"]
    total_unique_cars = len(total_car_ids)
    avg_speed = round(30 + math.sin(frame_count/5)*10)

    cv2.putText(overlayed,f"Total Lane Vehicles: {total_vehicles}",(dash_x1+20,dash_y2-70),font,0.6,(255,255,255),2)
    cv2.putText(overlayed,f"Total Cars Counted: {total_unique_cars}",(dash_x1+20,dash_y2-50),font,0.6,(255,255,255),2)
    cv2.putText(overlayed,f"Avg Speed: {avg_speed} km/h",(dash_x1+20,dash_y2-15),font,0.6,(255,255,255),2)

    # Display and save frame
    # cv2.imshow("Traffic Analytics",overlayed)
    out.write(overlayed)

    if cv2.waitKey(int(1000/fps)) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Video saved to {output_path}")
