"""Interactive editor for the saved parking slot polygons."""

import json
from pathlib import Path

import cv2
import numpy as np

from camera_devices import open_selected_camera


SLOTS_PATH = Path(__file__).resolve().with_name("parking_slots.json")
WINDOW_NAME = "SmartParking - Slot Editor"


def main():
    try:
        camera = open_selected_camera()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    slots = []
    current_points = []

    def mouse_callback(event, x, y, _flags, _param):
        nonlocal current_points
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        current_points.append([int(x), int(y)])
        if len(current_points) == 4:
            slot_id = f"P{len(slots) + 1:02d}"
            slots.append({"id": slot_id, "points": current_points.copy()})
            print(f"{slot_id} belgilandi: {current_points}")
            current_points = []

    try:
        cv2.namedWindow(WINDOW_NAME)
        cv2.setMouseCallback(WINDOW_NAME, mouse_callback)
        print("4 ta burchakni ketma-ket bosing.")
        print("S = saqlash | U = oxirgi joyni o'chirish")
        print("R = joriy nuqtalarni tozalash | Q = chiqish")

        while True:
            success, frame = camera.read()
            if not success or frame is None or frame.size == 0:
                print("Kamera kadrini o'qib bo'lmadi.")
                break

            display = frame.copy()
            for slot in slots:
                points = slot["points"]
                polygon = np.asarray(points, dtype=np.int32)
                cv2.polylines(display, [polygon], True, (0, 255, 0), 2)
                center_x = int(sum(point[0] for point in points) / 4)
                center_y = int(sum(point[1] for point in points) / 4)
                cv2.putText(
                    display, slot["id"], (center_x, center_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                )

            for point in current_points:
                cv2.circle(display, tuple(point), 5, (0, 0, 255), -1)
            for index in range(1, len(current_points)):
                cv2.line(
                    display, tuple(current_points[index - 1]),
                    tuple(current_points[index]), (0, 0, 255), 2,
                )
            cv2.putText(
                display,
                f"Slots: {len(slots)} | Points: {len(current_points)}/4",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 0), 2,
            )
            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                height, width = frame.shape[:2]
                data = {
                    "frame_width": width,
                    "frame_height": height,
                    "slots": slots,
                }
                SLOTS_PATH.write_text(
                    json.dumps(data, indent=4) + "\n", encoding="utf-8"
                )
                print(f"{len(slots)} ta parking joyi saqlandi: {SLOTS_PATH}")
            elif key == ord("u"):
                if current_points:
                    current_points.pop()
                elif slots:
                    removed = slots.pop()
                    print(f"{removed['id']} o'chirildi.")
            elif key == ord("r"):
                current_points = []
            elif key == ord("q"):
                break
    finally:
        camera.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":
    main()
