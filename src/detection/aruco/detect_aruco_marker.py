import cv2.aruco as aruco
import cv2

from src.data_processing.preprocessor import process_calibration_image

from .enum_aruco import ArucoEnum

def detect_aruco_marker(
   image: str,
   aruco_dict_type: int = ArucoEnum.DICT_6X6_50,
   use_preprocessing: bool = False,
   use_clahe: bool = True,
   use_sharpening: bool = True,
   preprocessing_debug: bool = False
) -> tuple:
   '''
   Detects ArUco markers in an image with optional preprocessing.  
   
   Args:
      image (str): Path to the input image.
      aruco_dict_type (int): Type of ArUco dictionary to use. Default is 8 (DICT_6X6_50).
      use_preprocessing (bool): Habilita pré-processamento da imagem. Default: False.
      use_clahe (bool): Habilita CLAHE no pré-processamento. Default: True.
      use_sharpening (bool): Habilita sharpening no pré-processamento. Default: True.
      preprocessing_debug (bool): Ativa logs de debug do pré-processamento. Default: False.
   Returns:
      tuple: The processed image, corners, and IDs of detected markers.
   '''
   
   if image is None:
      raise ValueError("Image not found.")
   
   # Convert to grayscale if the image is not already in grayscale
   if len(image.shape) == 3:
      gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
   else:
      gray = image
   
   # Pré-processamento de imagem (opcional)
   if use_preprocessing:
      gray = process_calibration_image(
         gray,
         use_grayscale=True,
         use_clahe=use_clahe,
         use_sharpening=use_sharpening,
         debug=preprocessing_debug
      )
   
   aruco_dict = aruco.getPredefinedDictionary(ArucoEnum(aruco_dict_type).value)
   parameters = aruco.DetectorParameters()
   
   parameters.cornerRefinementMethod = aruco.CORNER_REFINE_CONTOUR
   
   aruco_detector = aruco.ArucoDetector(aruco_dict, parameters)

   corners, ids, rejectedImgPoints = aruco_detector.detectMarkers(gray)

   if ids is not None:
      return corners, ids, rejectedImgPoints
   
   return None, None, None