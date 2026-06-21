import cv2.aruco as aruco
import cv2
import numpy as np

from src.data_processing.preprocessor import process_calibration_image
from .enum_aruco import ArucoEnum

def detect_aruco_marker(
   image: np.ndarray, # Corrigido: a entrada é a matriz da imagem, não o caminho em string
   aruco_dict_type: int = ArucoEnum.DICT_6X6_50.value,
   use_preprocessing: bool = False,
   use_clahe: bool = True,
   use_sharpening: bool = True,
   preprocessing_debug: bool = False,
   use_pdi_pipeline: bool = True # Nova flag para ativar o fluxo PDI da disciplina
) -> tuple:
   '''
   Detects ArUco markers in an image with optional preprocessing and explicit PDI pipeline.  
   
   Args:
      image (np.ndarray): Matriz da imagem de entrada.
      aruco_dict_type (int): Type of ArUco dictionary to use.
      use_preprocessing (bool): Habilita pré-processamento da imagem. Default: False.
      use_clahe (bool): Habilita CLAHE no pré-processamento. Default: True.
      use_sharpening (bool): Habilita sharpening no pré-processamento. Default: True.
      preprocessing_debug (bool): Ativa logs e janelas de debug. Default: False.
      use_pdi_pipeline (bool): Ativa as etapas de Suavização, Segmentação e Representação.
   Returns:
      tuple: The processed image corners, IDs of detected markers, and rejected points.
   '''
   
   if image is None:
      raise ValueError("Image not found.")
   
   # Convert to grayscale if the image is not already in grayscale
   if len(image.shape) == 3:
      gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
   else:
      gray = image
   
   # 1. Pré-processamento Base (Opcional: CLAHE / Sharpening)
   if use_preprocessing:
      gray = process_calibration_image(
         gray,
         use_grayscale=True,
         use_clahe=use_clahe,
         use_sharpening=use_sharpening,
         debug=preprocessing_debug
      )

   # ====================================================================
   # 2. PIPELINE DE PROCESSAMENTO DIGITAL DE IMAGENS (PDI) EXPLÍCITO
   # ====================================================================
   if use_pdi_pipeline:
      
      # ETAPA A: Filtro Passa-Baixa (Suavização)
      # O filtro de mediana remove o ruído (granulação) do sensor preservando 
      # rigorosamente as bordas retas (ideal para marcadores quadrados).
      gray_filtered = cv2.medianBlur(gray, 5)
      
      # ETAPA B: Segmentação (Limiarização)
      # Como o ArUco possui alto contraste, usamos o Método de Otsu invertido
      # para separar o fundo claro dos marcadores escuros.
      _, binary = cv2.threshold(gray_filtered, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
      
      # ETAPA C: Representação (Descritor de Região - Retangularidade)
      # Encontrar as bordas externas segmentadas
      contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
      
      # Criar uma máscara inicialmente preta
      mask = np.zeros_like(binary)
      
      for contour in contours:
         area = cv2.contourArea(contour)
         if area < 100: # Filtro de área mínima para ignorar ruído residual
            continue
            
         # Encontrar o Retângulo Envolvente (Bounding Box rotacionada)
         rect = cv2.minAreaRect(contour)
         box = cv2.boxPoints(rect)
         box = np.int32(box) # np.int32 é compatível com numpy 2.x
         box_area = cv2.contourArea(box)
         
         if box_area > 0:
            # Cálculo da Retangularidade (1.0 = Retângulo perfeito)
            retangularidade = area / box_area
            
            # Se a forma for fortemente retangular (> 80%), assumimos que pode ser um marcador
            if retangularidade > 0.80:
               # Desenhamos o contorno preenchido a branco na nossa máscara
               cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
      
      # Aplicação da Máscara:
      # Invertemos a máscara (marcadores ficam pretos, fundo branco).
      # Usando BITWISE_OR, tudo o que é fundo na máscara força a imagem original a ficar branca.
      # Os pixels internos dos marcadores são mantidos intactos para leitura do ID.
      gray = cv2.bitwise_or(gray, cv2.bitwise_not(mask))
      
      if preprocessing_debug:
         cv2.imshow("PDI - Mascara de Retangularidade", mask)
         cv2.imshow("PDI - Imagem Filtrada para Deteccao", gray)

   # ====================================================================
   # 3. Detecção Nativa do ArUco
   # ====================================================================
   
   try:
       # Lidar com instâncias ou valores passados no aruco_dict_type
       dict_value = aruco_dict_type.value if hasattr(aruco_dict_type, 'value') else aruco_dict_type
       aruco_dict = aruco.getPredefinedDictionary(dict_value)
   except ValueError:
       aruco_dict = aruco.getPredefinedDictionary(aruco_dict_type)
       
   parameters = aruco.DetectorParameters()
   parameters.cornerRefinementMethod = aruco.CORNER_REFINE_CONTOUR
   
   aruco_detector = aruco.ArucoDetector(aruco_dict, parameters)
   corners, ids, rejectedImgPoints = aruco_detector.detectMarkers(gray)

   if ids is not None:
      return corners, ids, rejectedImgPoints
   
   return None, None, None