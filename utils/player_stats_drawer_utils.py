import cv2
import math


def _format_speed(val):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "  -  "
    return f"{val:.1f}"


def draw_player_stats(frame, row):
    """Draw the player-stats overlay for one frame using one DataFrame row."""
    player_1_shot_speed = row['player_1_last_shot_speed']
    player_2_shot_speed = row['player_2_last_shot_speed']
    player_3_shot_speed = row['player_3_last_shot_speed']
    player_4_shot_speed = row['player_4_last_shot_speed']
    player_1_speed = row['player_1_last_player_speed']
    player_2_speed = row['player_2_last_player_speed']
    player_3_speed = row['player_3_last_player_speed']
    player_4_speed = row['player_4_last_player_speed']

    avg_player_1_shot_speed = row['player_1_average_shot_speed']
    avg_player_2_shot_speed = row['player_2_average_shot_speed']
    avg_player_3_shot_speed = row['player_3_average_shot_speed']
    avg_player_4_shot_speed = row['player_4_average_shot_speed']

    player_1_shots = int(row['player_1_number_of_shots'])
    player_2_shots = int(row['player_2_number_of_shots'])
    player_3_shots = int(row['player_3_number_of_shots'])
    player_4_shots = int(row['player_4_number_of_shots'])

    width = 700
    height = 240

    start_x = frame.shape[1] - 700
    start_y = frame.shape[0] - height
    end_x = start_x + width
    end_y = start_y + height

    overlay = frame.copy()
    cv2.rectangle(overlay, (start_x, start_y), (end_x, end_y), (0, 0, 0), -1)
    alpha = 0.5
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    text = "     Player 1     Player 2     Player 3     Player 4"
    cv2.putText(frame, text, (start_x + 80, start_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, "Shot Speed", (start_x + 10, start_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    text = f"{player_1_shot_speed:.1f} km/h    {player_2_shot_speed:.1f} km/h   {player_3_shot_speed:.1f} km/h    {player_4_shot_speed:.1f} km/h"
    cv2.putText(frame, text, (start_x + 130, start_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.putText(frame, "Player Speed", (start_x + 10, start_y + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    text = f"{player_1_speed:.1f} km/h    {player_2_speed:.1f} km/h  {player_3_speed:.1f} km/h    {player_4_speed:.1f} km/h   "
    cv2.putText(frame, text, (start_x + 130, start_y + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.putText(frame, "avg. S. Speed", (start_x + 10, start_y + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    text = f"{_format_speed(avg_player_1_shot_speed)} km/h    {_format_speed(avg_player_2_shot_speed)} km/h   {_format_speed(avg_player_3_shot_speed)} km/h    {_format_speed(avg_player_4_shot_speed)} km/h"
    cv2.putText(frame, text, (start_x + 130, start_y + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.putText(frame, "Shots", (start_x + 10, start_y + 205), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    text = f"{player_1_shots:<13}  {player_2_shots:<13}  {player_3_shots:<13}  {player_4_shots}"
    cv2.putText(frame, text, (start_x + 130, start_y + 205), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return frame
