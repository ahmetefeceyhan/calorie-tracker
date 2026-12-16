"""M1 — train (Rol B). configs/m1.yaml'ı okur.

Adımlar: SigLIP2 görüntü kodlayıcı + lineer baş → val seti ile temperature scaling (calibrate) →
ai-edge-torch ile LiteRT (fp32/fp16/int8) → her formatta top-1/3/5 + ECE (eval). Embedding (768-d) de çıktı olmalı.
TODO: bkz. docs/IS_BOLUMU.md, Rol B.
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
