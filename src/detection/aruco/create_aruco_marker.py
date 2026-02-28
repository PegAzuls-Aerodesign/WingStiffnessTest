import cv2.aruco as aruco
import cv2
import numpy as np
import os

try:
    from .enum_aruco import ArucoEnum
except ImportError:
    from enum_aruco import ArucoEnum

def create_aruco(marker_id: int, marker_size: int = 200, dictionary_type: str = 'DICT_6X6_250', save:bool = False) -> np.ndarray:
   """
   Create an ArUco marker image.
   
   Args:
      marker_id (int): The ID of the marker to create.
      marker_size (int): The size of the marker in pixels (default is 200).
      dictionary_type (str): The type of ArUco dictionary to use (default is 'DICT_6X6_250').
   Returns:
      np.ndarray: The generated ArUco marker image.
   """
   
   marker_image = np.zeros((marker_size, marker_size), dtype=np.uint8)
   
   attribute = getattr(aruco, dictionary_type)
   aruco_dict = aruco.getPredefinedDictionary(attribute)
   
   marker_image = aruco.generateImageMarker(aruco_dict, marker_id, marker_size, marker_image)
   
   if save:
      filename = f"assets/output/aruco_marker_{marker_id}.png"
      cv2.imwrite(filename, marker_image)
      print(f"Marker saved as {filename}")
   
   return marker_image

def create_calibration_board(
    board_type: str = 'charuco',
    squares_x: int = 11,
    squares_y: int = 8,
    square_length_px: int = 150,
    marker_length_px: int = 110,
    dictionary_type: int = aruco.DICT_4X4_250,
    output_file: str = "assets/output/calibration_board.png",
    margin_px: int = 50,
    legacy_pattern: bool = False
) -> np.ndarray:
    """
    Generate and save an image of a ChArUco board or a Chessboard for camera calibration.
    
    Args:
        board_type (str): 'charuco' or 'chessboard'.
        squares_x (int): Horizontal number of squares (including the outer border).
        squares_y (int): Vertical number of squares.
        square_length_px (int): Size of each square side in pixels.
        marker_length_px (int): Size of the internal marker in pixels (only for ChArUco).
        dictionary_type (int): ArUco dictionary (only for ChArUco).
        output_file (str): Path to save the generated image.
        margin_px (int): Width of the white margin around the board in pixels.
        legacy_pattern (bool): If True, uses the legacy pattern for ChArUco (only for ChArUco).
        
    Returns:
        np.ndarray: The generated image.
    """
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    image_width = squares_x * square_length_px + 2 * margin_px
    image_height = squares_y * square_length_px + 2 * margin_px
    image_size = (image_width, image_height)
    
    if board_type.lower() == 'charuco':
        dictionary = aruco.getPredefinedDictionary(dictionary_type)
        
        board = aruco.CharucoBoard(
            (squares_x, squares_y),
            square_length_px,
            marker_length_px,
            dictionary
        )
        
        if legacy_pattern:
            board.setLegacyPattern(True)
            
        img = board.generateImage(image_size, marginSize=margin_px)
        
        cv2.imwrite(output_file, img)
        print(f"ChArUco board saved in: {output_file} (Resolution: {image_width}x{image_height})")
        return img
        
    elif board_type.lower() == 'chessboard':
        img = np.ones((image_height, image_width), dtype=np.uint8) * 255 # Fundo branco
        
        for y in range(squares_y):
            for x in range(squares_x):
                if (x + y) % 2 == 1:
                    top_left_x = margin_px + x * square_length_px
                    top_left_y = margin_px + y * square_length_px
                    img[top_left_y:top_left_y + square_length_px, top_left_x:top_left_x + square_length_px] = 0
        
        cv2.imwrite(output_file, img)
        print(f"Chessboard saved in: {output_file} (Resolution: {image_width}x{image_height})")
        return img
        
    else:
        raise ValueError("Invalid board type. Use 'charuco' or 'chessboard'.")

# use example
if __name__ == "__main__":
    
    create_calibration_board(
        board_type='charuco',
        squares_x=11, # 11 quadrados = 10 cantos internos 
        squares_y=8,  # 8 quadrados = 7 cantos internos
        square_length_px=150, 
        marker_length_px=115,
        dictionary_type=ArucoEnum.DICT_4X4_250.value,
        output_file="assets/output/charuco_4x4_11x8.png",
    )
    
    create_calibration_board(
        board_type='chessboard',
        squares_x=11,
        squares_y=8,
        square_length_px=100,
        output_file="assets/output/chessboard_11x8.png"
    )