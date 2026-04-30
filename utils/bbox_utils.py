def get_center_of_bbox(bbox):
    x1, y1, x2, y2 = bbox
    center_x = int((x1 + x2) / 2)
    center_y = int((y1 + y2) / 2)
    return center_x, center_y

def calculate_distance(point1, point2):
    x1, y1 = point1
    x2, y2 = point2
    distance = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
    return distance

def get_foot_position(player_bbox):
    x1, y1, x2, y2 = player_bbox
    foot_x = int((x1 + x2) / 2)
    foot_y = y2
    return foot_x, foot_y
