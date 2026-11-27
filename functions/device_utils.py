def get_device():
    """Detecta e retorna o device apropriado para PyTorch em sistemas AMD/NVIDIA/CPU.

    Retorna uma tupla (device_obj, backend_str) onde:
    - device_obj: objeto compatível com `torch.device` ou o dispositivo do `torch_directml` (ex: `torch_directml.device()`).
    - backend_str: 'directml', 'cuda' ou 'cpu'
    """
    # Tenta DirectML (Windows + AMD)
    try:
        import torch_directml
        d = torch_directml.device()
        return d, 'directml'
    except Exception:
        pass

    # Tenta CUDA/ROCm via PyTorch
    try:
        import torch
        if torch.cuda.is_available():
            return torch.device('cuda'), 'cuda'
    except Exception:
        pass

    # Fallback para CPU
    try:
        import torch
        return torch.device('cpu'), 'cpu'
    except Exception:
        return 'cpu', 'cpu'
