import cv2


KEYPOINT_LABELS = {
    0: "Bottom-left corner",
    1: "Bottom-right corner",
    2: "Left service near",
    3: "Center service near",
    4: "Right service near",
    5: "Left net",
    6: "Right net",
    7: "Left service far",
    8: "Center service far",
    9: "Right service far",
    10: "Top-left corner",
    11: "Top-right corner",
}

TOTAL_KEYPOINTS = 12


def select_court_keypoints(frame):
    """
    Opens an OpenCV window showing the given frame and lets the user
    click to place court keypoints (IDs 0-11) in order.

    Returns:
        list of (id, x, y) tuples
    """
    points = []
    display = frame.copy()
    window_name = "Select Court Keypoints (click in order 0-11)"

    def _redraw():
        nonlocal display
        display = frame.copy()

        next_idx = len(points)
        if next_idx < TOTAL_KEYPOINTS:
            label = KEYPOINT_LABELS.get(next_idx, f"Point {next_idx}")
            msg = f"Click point {next_idx}: {label}   |   Right-click: undo   |   Enter: confirm"
        else:
            msg = "All 12 points placed. Press Enter to confirm or right-click to undo."
        cv2.rectangle(display, (0, 0), (display.shape[1], 50), (0, 0, 0), -1)
        cv2.putText(
            display, msg, (10, 35),
            cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2,
        )

        for i, (px, py) in enumerate(points):
            cv2.circle(display, (px, py), 6, (0, 255, 0), -1)
            cv2.circle(display, (px, py), 8, (255, 255, 255), 2)
            cv2.putText(
                display, str(i), (px + 10, py - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )

    last_click_tick = [0]

    def _on_mouse(event, x, y, flags, param):
        # debounce: ignore clicks within 300ms of the last one
        now = cv2.getTickCount()
        elapsed_ms = (now - last_click_tick[0]) / cv2.getTickFrequency() * 1000
        if elapsed_ms < 300:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) < TOTAL_KEYPOINTS:
                last_click_tick[0] = now
                points.append((x, y))
                _redraw()
                cv2.imshow(window_name, display)
        elif event == cv2.EVENT_RBUTTONDOWN:
            if points:
                last_click_tick[0] = now
                points.pop()
                _redraw()
                cv2.imshow(window_name, display)

    _redraw()
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, min(frame.shape[1], 1280), min(frame.shape[0], 720))
    cv2.imshow(window_name, display)
    cv2.setMouseCallback(window_name, _on_mouse)

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyWindow(window_name)
            return []
        if key in (13, 32):
            if len(points) >= 4:
                break

    cv2.destroyWindow(window_name)

    keypoints = [(i, x, y) for i, (x, y) in enumerate(points)]
    return keypoints
