import logging

import cv2
import numpy as np

from constants import NO_MANS_LAND_LENGTH, SERVICE_WIDTH, LINE_WIDTH
from utils import convert_meters_to_pixel_distance, get_foot_position, get_center_of_bbox

logger = logging.getLogger(__name__)

class MiniCourt:
    _WIDTH_FRACTION = 0.20
    _HEIGHT_TO_WIDTH = 1.8
    _BUFFER_FRACTION = 0.20
    _PADDING_FRACTION = 0.08

    def __init__(self, frame_width: int):
        """frame_width is the input video width in pixels. All mini-court
        dimensions scale from it."""
        self.drawing_rectangle_width = int(frame_width * self._WIDTH_FRACTION)
        self.drawing_rectangle_height = int(
            self.drawing_rectangle_width * self._HEIGHT_TO_WIDTH
        )
        self.buffer = int(self.drawing_rectangle_width * self._BUFFER_FRACTION)
        self.padding_court = int(self.drawing_rectangle_width * self._PADDING_FRACTION)

        self.set_canvas_background_box_position(frame_width)
        self.set_mini_court_position()
        self.set_court_drawing_keypoints()
        self.set_court_lines()
        
    def set_mini_court_position(self):
        self.court_start_x = self.start_x + self.padding_court
        self.court_end_x = self.end_x - self.padding_court
        self.court_start_y = self.start_y + self.padding_court
        self.court_end_y = self.end_y - self.padding_court
        self.court_drawing_width = self.court_end_x - self.court_start_x
    
    def convert_meters_to_pixels(self, meter_distance):
        return convert_meters_to_pixel_distance(meter_distance, LINE_WIDTH, self.court_drawing_width)
    
    def set_court_drawing_keypoints(self):
        sx, ex = self.court_start_x, self.court_end_x
        sy, ey = self.court_start_y, self.court_end_y
        nml = self.convert_meters_to_pixels(NO_MANS_LAND_LENGTH)
        sw = self.convert_meters_to_pixels(SERVICE_WIDTH)
        lw = self.convert_meters_to_pixels(LINE_WIDTH)

        self.drawing_key_points = np.array([
            [sx,      ey],        # 0  bottom-left baseline
            [ex,      ey],        # 1  bottom-right baseline
            [sx,      ey - nml],  # 2  bottom no-man's-land, left
            [sx + sw, ey - nml],  # 3  bottom no-man's-land, center
            [ex,      ey - nml],  # 4  bottom no-man's-land, right
            [sx,      ey - lw],   # 5  net, left
            [ex,      ey - lw],   # 6  net, right
            [sx,      sy + nml],  # 7  top no-man's-land, left
            [sx + sw, sy + nml],  # 8  top no-man's-land, center
            [ex,      sy + nml],  # 9  top no-man's-land, right
            [sx,      sy],        # 10 top-left baseline
            [ex,      sy],        # 11 top-right baseline
        ], dtype=np.float32)
        
    
    def set_canvas_background_box_position(self, frame_width):
        self.end_x = frame_width - self.buffer
        self.end_y = self.buffer + self.drawing_rectangle_height
        self.start_x = self.end_x - self.drawing_rectangle_width
        self.start_y = self.end_y - self.drawing_rectangle_height
        
    def set_court_lines(self):
        self.lines = [
            (0,1), (2,4), (7,9), (10,11), (0,10), (1,11), (3,8)
        ]
        
    def draw_court(self, frame):
        pts = self.drawing_key_points.astype(int)

        for x, y in pts:
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

        for a, b in self.lines:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 0, 0), 2)

        cv2.line(frame, tuple(pts[5]), tuple(pts[6]), (0, 255, 0), 2)

        return frame

    
    def draw_background_rectangle(self, frame):
        shapes = np.zeros_like(frame, np.uint8)
        cv2.rectangle(
            shapes, (self.start_x, self.start_y), (self.end_x, self.end_y),
            (255, 255, 255), cv2.FILLED,
        )
        alpha = 0.5
        mask = shapes.astype(bool)
        blended = cv2.addWeighted(frame, alpha, shapes, 1 - alpha, 0)
        frame[mask] = blended[mask]
        return frame
    
    def draw_mini_court(self, frame):
        frame = self.draw_background_rectangle(frame)
        frame = self.draw_court(frame)
        return frame
    
    def get_start_point_of_mini_court(self):
        return (self.court_start_x, self.court_start_y)
    
    def get_width_of_mini_court(self):
        return self.court_drawing_width
    
    # Homography quality thresholds
    _HOMOGRAPHY_RANSAC_REPROJ_PX = 5.0
    _HOMOGRAPHY_MIN_INLIER_RATIO = 0.6

    def _compute_homography(self, src_points, dst_points):
        """
        Fit a homography with RANSAC and validate the result.

        Returns the 3x3 matrix on success, or None if there aren't enough
        points, the fit fails, or too many points were rejected as outliers.
        """
        if len(src_points) < 4:
            logger.warning(
                "homography skipped: only %d keypoints (need >= 4)",
                len(src_points),
            )
            return None

        H, mask = cv2.findHomography(
            src_points, dst_points, cv2.RANSAC, self._HOMOGRAPHY_RANSAC_REPROJ_PX
        )
        if H is None:
            logger.warning(
                "homography fit failed (points may be collinear or degenerate)"
            )
            return None

        n_inliers = int(mask.sum())
        inlier_ratio = n_inliers / len(mask)
        if inlier_ratio < self._HOMOGRAPHY_MIN_INLIER_RATIO:
            logger.warning(
                "homography inliers %d/%d (%.0f%%) — keypoints likely noisy; "
                "mini-court positions may be unreliable",
                n_inliers, len(mask), inlier_ratio * 100,
            )

        return H

    def get_mini_court_coordinates(self, object_position, transformation_matrix):
        """
        Uses the homography matrix to transform a point from camera view to mini-court view.
        """
        if transformation_matrix is None:
            return None
            
        object_position = np.array([object_position], dtype=np.float32)
        object_position = object_position.reshape(1, 1, 2)
        
        mini_court_player_position = cv2.perspectiveTransform(object_position, transformation_matrix)
        
        mini_court_player_x = mini_court_player_position[0][0][0]
        mini_court_player_y = mini_court_player_position[0][0][1]
        
        return (mini_court_player_x, mini_court_player_y)


    def convert_bounding_boxes_to_mini_court_coordinates(self, player_bboxes, ball_bboxes, original_court_key_points): 
        """
        Calculates Homography and maps points.
        Assumes original_court_key_points is a list of tuples/lists: [index, x, y]
        """
        
        output_player_boxes = []
        output_ball_boxes = []

        src_points = []
        dst_points = []
        
        for point in original_court_key_points:
            idx = point[0]
            x = point[1]
            y = point[2]

            src_points.append([x, y])
            dst_points.append(self.drawing_key_points[idx].tolist())

        src_points = np.float32(src_points)
        dst_points = np.float32(dst_points)

        transformation_matrix = self._compute_homography(src_points, dst_points)

        for frame_num, frame_players in enumerate(player_bboxes):
            ball_box = ball_bboxes[frame_num].get(1)
            if not frame_players or ball_box is None:
                output_player_boxes.append({})
                output_ball_boxes.append({})
                continue

            frame_player_mini_court = {}
            for player_id, bbox in frame_players.items():
                foot_position = get_foot_position(bbox)
                mini_court_player_position = self.get_mini_court_coordinates(
                    foot_position, transformation_matrix
                )
                if mini_court_player_position is not None:
                    frame_player_mini_court[player_id] = mini_court_player_position

            ball_position = get_center_of_bbox(ball_box)
            mini_court_ball_position = self.get_mini_court_coordinates(
                ball_position, transformation_matrix
            )
            frame_ball_mini_court = (
                {1: mini_court_ball_position}
                if mini_court_ball_position is not None
                else {}
            )

            output_player_boxes.append(frame_player_mini_court)
            output_ball_boxes.append(frame_ball_mini_court)

        return output_player_boxes, output_ball_boxes
    
    def draw_points_on_minicourt(self, frame, positions, color=(0, 255, 0)):
        for _, position in positions.items():
            x, y = int(position[0]), int(position[1])
            cv2.circle(frame, (x, y), 5, color, -1)
        return frame