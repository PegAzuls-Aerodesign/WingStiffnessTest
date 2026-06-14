import cv2
import numpy as np
from typing import Tuple


def apply_grayscale(image: np.ndarray) -> np.ndarray:
    '''
    Converte a imagem para escala de cinza se ainda não estiver.
    
    Args:
        image (np.ndarray): Imagem de entrada (BGR ou Grayscale).
    
    Returns:
        np.ndarray: Imagem em escala de cinza.
    '''
    if len(image.shape) == 3:
        # Imagem colorida (BGR) - converter para cinza
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        # Já está em escala de cinza
        gray = image
    
    return gray


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    '''
    Aplica Equalização de Histograma Adaptativa (CLAHE) à imagem.
    Melhora o contraste local e a detecção em regiões com iluminação variável.
    
    Args:
        image (np.ndarray): Imagem em escala de cinza.
        clip_limit (float): Limite de clipping para CLAHE. Default: 2.0.
        tile_grid_size (Tuple[int, int]): Tamanho da grade de tiles. Default: (8, 8).
    
    Returns:
        np.ndarray: Imagem com CLAHE aplicado.
    '''
    if len(image.shape) != 2:
        raise ValueError("apply_clahe: A imagem deve estar em escala de cinza (1 canal).")
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced = clahe.apply(image)
    
    return enhanced


def apply_sharpening(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    '''
    Aplica filtro de nitidez (Unsharp Masking) à imagem.
    Aumenta a definição das bordas dos marcadores ArUco.
    
    Args:
        image (np.ndarray): Imagem de entrada (pode ser colorida ou cinza).
        strength (float): Intensidade do filtro de nitidez. Default: 1.0.
    
    Returns:
        np.ndarray: Imagem com filtro de nitidez aplicado.
    '''
    # Kernel de nitidez (Unsharp Masking kernel)
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=np.float32) * strength
    
    sharpened = cv2.filter2D(image, -1, kernel)
    
    return sharpened


def process_calibration_image(
    image: np.ndarray,
    use_grayscale: bool = True,
    use_clahe: bool = True,
    use_sharpening: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: Tuple[int, int] = (8, 8),
    sharpening_strength: float = 1.0,
    debug: bool = False
) -> np.ndarray:
    '''
    Orquestra o pipeline de pré-processamento de imagem para calibração.
    
    Fluxo: imagem original → grayscale → CLAHE → sharpening → imagem processada
    
    Args:
        image (np.ndarray): Imagem de entrada (BGR ou Grayscale).
        use_grayscale (bool): Habilita conversão para escala de cinza. Default: True.
        use_clahe (bool): Habilita CLAHE (Contrast Limited Adaptive Histogram Equalization). Default: True.
        use_sharpening (bool): Habilita filtro de nitidez. Default: True.
        clahe_clip_limit (float): Parâmetro clipLimit do CLAHE. Default: 2.0.
        clahe_tile_grid_size (Tuple[int, int]): Tamanho da grade de tiles do CLAHE. Default: (8, 8).
        sharpening_strength (float): Intensidade do filtro de nitidez. Default: 1.0.
        debug (bool): Ativa logs de debug. Default: False.
    
    Returns:
        np.ndarray: Imagem processada conforme os filtros ativados.
    '''
    processed_image = image.copy()
    
    if debug:
        active_filters = []
        if use_grayscale:
            active_filters.append("Grayscale")
        if use_clahe:
            active_filters.append("CLAHE")
        if use_sharpening:
            active_filters.append("Sharpening")
        print(f"[Preprocessor] Filtros ativos: {', '.join(active_filters) if active_filters else 'Nenhum'}")
    
    # Etapa 1: Conversão para escala de cinza
    if use_grayscale:
        processed_image = apply_grayscale(processed_image)
        if debug:
            print("[Preprocessor] ✓ Conversão para grayscale aplicada")
    
    # Etapa 2: CLAHE (Adaptive Histogram Equalization)
    if use_clahe:
        # Garantir que a imagem está em grayscale antes de aplicar CLAHE
        if len(processed_image.shape) == 3:
            processed_image = apply_grayscale(processed_image)
        
        processed_image = apply_clahe(
            processed_image,
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid_size
        )
        if debug:
            print(f"[Preprocessor] ✓ CLAHE aplicado (clipLimit={clahe_clip_limit}, tileGrid={clahe_tile_grid_size})")
    
    # Etapa 3: Filtro de nitidez
    if use_sharpening:
        processed_image = apply_sharpening(processed_image, strength=sharpening_strength)
        if debug:
            print(f"[Preprocessor] ✓ Sharpening aplicado (strength={sharpening_strength})")
    
    return processed_image


def display_preprocessing_comparison(original: np.ndarray, processed: np.ndarray, title: str = "Comparação: Original vs Processada") -> None:
    '''
    Exibe a imagem original e processada lado a lado para debug visual.
    
    Args:
        original (np.ndarray): Imagem original.
        processed (np.ndarray): Imagem processada.
        title (str): Título da janela. Default: "Comparação: Original vs Processada".
    '''
    # Garantir que ambas tenham o mesmo número de canais para concatenação
    if len(original.shape) == 2 and len(processed.shape) == 2:
        # Ambas em grayscale
        comparison = np.hstack((original, processed))
    elif len(original.shape) == 3 and len(processed.shape) == 2:
        # Original colorida, processada em grayscale - converter processada para BGR
        processed_bgr = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        comparison = np.hstack((original, processed_bgr))
    else:
        # Ambas coloridas ou outra combinação
        comparison = np.hstack((original, processed))
    
    cv2.imshow(title, comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Em src/data_processing/preprocessor.py
def apply_low_pass_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    # Filtro de Mediana é ótimo para ArUco pois preserva bordas retas eliminando ruído sal e pimenta
    return cv2.medianBlur(image, kernel_size)
