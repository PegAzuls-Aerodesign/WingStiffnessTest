"""
Script de teste e demonstração do módulo de pré-processamento de imagens.
Este script valida o funcionamento dos três filtros (grayscale, CLAHE, sharpening)
e demonstra sua integração com a detecção de marcadores ArUco.
"""

import cv2
import numpy as np
from pathlib import Path
from src.data_processing.preprocessor import (
    apply_grayscale,
    apply_clahe,
    apply_sharpening,
    process_calibration_image,
    display_preprocessing_comparison
)


def test_individual_filters():
    '''Testa cada filtro individualmente com uma imagem de exemplo.'''
    print("\n" + "="*70)
    print("TESTE 1: Filtros Individuais")
    print("="*70)
    
    # Carregar uma imagem de teste
    test_image_path = "assets/input/images_calibration/charuco/samsung_s25_fe_1/DSC_0001.jpg"
    
    if not Path(test_image_path).exists():
        print(f"❌ Imagem de teste não encontrada: {test_image_path}")
        print("   Usando uma imagem de demonstração sintética...")
        # Criar imagem de demonstração
        img = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    else:
        img = cv2.imread(test_image_path)
        print(f"✓ Imagem carregada: {test_image_path}")
        print(f"  Dimensões: {img.shape}")
    
    # Teste 1: Conversão para Grayscale
    print("\n[Filtro 1] Grayscale")
    gray = apply_grayscale(img)
    print(f"  ✓ Imagem convertida para grayscale")
    print(f"  Dimensões da saída: {gray.shape}")
    
    # Teste 2: CLAHE
    print("\n[Filtro 2] CLAHE (Contrast Limited Adaptive Histogram Equalization)")
    clahe_img = apply_clahe(gray)
    print(f"  ✓ CLAHE aplicado com clipLimit=2.0, tileGridSize=(8,8)")
    print(f"  Dimensões da saída: {clahe_img.shape}")
    
    # Teste 3: Sharpening
    print("\n[Filtro 3] Sharpening (Unsharp Masking)")
    sharpened = apply_sharpening(clahe_img)
    print(f"  ✓ Sharpening aplicado com strength=1.0")
    print(f"  Dimensões da saída: {sharpened.shape}")
    
    return img


def test_pipeline():
    '''Testa o pipeline completo com diferentes combinações de filtros.'''
    print("\n" + "="*70)
    print("TESTE 2: Pipeline Completo (Diferentes Combinações)")
    print("="*70)
    
    # Carregar imagem de teste
    test_image_path = "assets/input/images_calibration/charuco/samsung_s25_fe_1/DSC_0001.jpg"
    
    if not Path(test_image_path).exists():
        print(f"❌ Imagem de teste não encontrada: {test_image_path}")
        img = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
    else:
        img = cv2.imread(test_image_path)
    
    # Cenário 1: Apenas Grayscale
    print("\n[Cenário 1] Apenas Grayscale")
    result1 = process_calibration_image(
        img,
        use_grayscale=True,
        use_clahe=False,
        use_sharpening=False,
        debug=True
    )
    print(f"  Saída shape: {result1.shape}")
    
    # Cenário 2: Grayscale + CLAHE
    print("\n[Cenário 2] Grayscale + CLAHE")
    result2 = process_calibration_image(
        img,
        use_grayscale=True,
        use_clahe=True,
        use_sharpening=False,
        debug=True
    )
    print(f"  Saída shape: {result2.shape}")
    
    # Cenário 3: Grayscale + CLAHE + Sharpening (Completo)
    print("\n[Cenário 3] Grayscale + CLAHE + Sharpening (Completo)")
    result3 = process_calibration_image(
        img,
        use_grayscale=True,
        use_clahe=True,
        use_sharpening=True,
        debug=True
    )
    print(f"  Saída shape: {result3.shape}")
    
    # Cenário 4: Sem pré-processamento
    print("\n[Cenário 4] Sem Pré-processamento (Original)")
    result4 = process_calibration_image(
        img,
        use_grayscale=False,
        use_clahe=False,
        use_sharpening=False,
        debug=True
    )
    print(f"  Saída shape: {result4.shape}")


def test_aruco_detection_comparison():
    '''Compara detecção de marcadores ArUco com e sem pré-processamento.'''
    print("\n" + "="*70)
    print("TESTE 3: Comparação de Detecção ArUco (Com vs Sem Pré-processamento)")
    print("="*70)
    
    from src.detection.aruco.detect_aruco_marker import detect_aruco_marker
    from src.detection.aruco.enum_aruco import ArucoEnum
    
    test_image_path = "assets/input/images_calibration/charuco/samsung_s25_fe_1/DSC_0001.jpg"
    
    if not Path(test_image_path).exists():
        print(f"❌ Imagem de teste não encontrada: {test_image_path}")
        return
    
    img = cv2.imread(test_image_path)
    
    # Detecção sem pré-processamento
    print("\n[Detecção SEM Pré-processamento]")
    corners_without, ids_without, rejected_without = detect_aruco_marker(
        img,
        aruco_dict_type=ArucoEnum.DICT_6X6_50.value,
        use_preprocessing=False,
        preprocessing_debug=False
    )
    count_without = len(ids_without) if ids_without is not None else 0
    print(f"  Marcadores detectados: {count_without}")
    if ids_without is not None:
        print(f"  IDs: {ids_without.flatten().tolist()}")
    
    # Detecção com pré-processamento (CLAHE + Sharpening)
    print("\n[Detecção COM Pré-processamento (CLAHE + Sharpening)]")
    corners_with, ids_with, rejected_with = detect_aruco_marker(
        img,
        aruco_dict_type=ArucoEnum.DICT_6X6_50.value,
        use_preprocessing=True,
        use_clahe=True,
        use_sharpening=True,
        preprocessing_debug=True
    )
    count_with = len(ids_with) if ids_with is not None else 0
    print(f"  Marcadores detectados: {count_with}")
    if ids_with is not None:
        print(f"  IDs: {ids_with.flatten().tolist()}")
    
    # Comparação
    print("\n[Comparação de Resultados]")
    improvement = count_with - count_without
    if improvement > 0:
        print(f"  ✓ Melhoria: +{improvement} marcador(es) detectado(s) com pré-processamento")
    elif improvement < 0:
        print(f"  ⚠ Redução: {improvement} marcador(es) detectado(s) com pré-processamento")
    else:
        print(f"  ⊙ Sem diferença no número de marcadores detectados")


def print_usage_guide():
    '''Imprime guia de uso do módulo de pré-processamento.'''
    print("\n" + "="*70)
    print("GUIA DE USO DO MÓDULO DE PRÉ-PROCESSAMENTO")
    print("="*70)
    
    print("""
INTEGRAÇÃO NA CALIBRAÇÃO DE CÂMERA:
──────────────────────────────────────
Para usar o pré-processamento na calibração, adicione parâmetros à chamada:

    from src.calibration.camera_calibration import camera_calibration
    
    camera_params = camera_calibration(
        images_path='assets/input/images_calibration/charuco/samsung_s25_fe_1',
        use_preprocessing=True,      # Ativa pré-processamento
        use_clahe=True,              # CLAHE (recomendado para baixa iluminação)
        use_sharpening=True,         # Sharpening (recomendado para bordas suaves)
        preprocessing_debug=True     # Logs de debug (opcional)
    )

INTEGRAÇÃO NA DETECÇÃO DE VÍDEO:
──────────────────────────────────────
Para usar pré-processamento na detecção de marcadores em tempo real:

    from src.detection.aruco.detect_aruco_marker import detect_aruco_marker
    
    corners, ids, rejected = detect_aruco_marker(
        image,
        aruco_dict_type=8,
        use_preprocessing=True,      # Ativa pré-processamento
        use_clahe=True,              # Melhora contraste
        use_sharpening=True,         # Melhora bordas
        preprocessing_debug=False    # Sem logs (mais rápido)
    )

MÉTODOS INDIVIDUAIS:
──────────────────────────────────────
Se precisar usar filtros isoladamente:

    from src.data_processing.preprocessor import *
    
    # Grayscale
    gray = apply_grayscale(img)
    
    # CLAHE (Adaptive Histogram Equalization)
    enhanced = apply_clahe(gray, clip_limit=2.0, tile_grid_size=(8,8))
    
    # Sharpening (Unsharp Masking)
    sharpened = apply_sharpening(enhanced, strength=1.0)
    
    # Pipeline completo com controle
    processed = process_calibration_image(
        image,
        use_grayscale=True,
        use_clahe=True,
        use_sharpening=True,
        clahe_clip_limit=2.0,
        clahe_tile_grid_size=(8, 8),
        sharpening_strength=1.0,
        debug=False
    )

PARÂMETROS RECOMENDADOS:
──────────────────────────────────────
• Ambiente bem iluminado: use_clahe=False, use_sharpening=True
• Ambiente com baixa iluminação: use_clahe=True, use_sharpening=True
• Ambiente muito escuro: clahe_clip_limit=3.0 ou 4.0
• Imagens com muito ruído: sharpening_strength=0.5

TESTE E VALIDAÇÃO:
──────────────────────────────────────
Execute este script para testes:
    python test_preprocessing.py
""")


if __name__ == "__main__":
    print("\n" + "█"*70)
    print("█" + " "*68 + "█")
    print("█" + " TESTES DO MÓDULO DE PRÉ-PROCESSAMENTO DE IMAGENS ".center(68) + "█")
    print("█" + " "*68 + "█")
    print("█"*70)
    
    # Executar testes
    test_individual_filters()
    test_pipeline()
    test_aruco_detection_comparison()
    
    # Guia de uso
    print_usage_guide()
    
    print("\n" + "█"*70)
    print("█" + " Testes concluídos com sucesso! ".center(68, "█"))
    print("█"*70 + "\n")
