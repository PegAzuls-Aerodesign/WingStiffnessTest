import cv2.aruco as aruco
import cv2
import numpy as np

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
      filename = f"assets\\output\\aruco_marker_{marker_id}.png"
      cv2.imwrite(filename, marker_image)
      print(f"Marker saved as {filename}")
   
   return marker_image

def create_aruco_board(marker_quantity: int, marker_ids_list: list = None) -> np.ndarray:
   """
   Create an ArUco board with a specified number of markers.
   
   Args:
      marker_quantity (int): The number of markers to include in the board.
      marker_ids_list (list): Optional list of marker IDs to use. If None, sequential IDs will be used.
   Returns:
      np.ndarray: The generated ArUco board image.
   """
   aruco_markers = []
   
   if marker_ids_list is None:
      marker_ids_list = [i for i in range(marker_quantity)]
   
   for marker_id in marker_ids_list:
      marker_image = create_aruco(marker_id)
      aruco_markers.append(marker_image)
   
   # TO-DO: board aruco
   board = np.ndarray([])
   
   return board