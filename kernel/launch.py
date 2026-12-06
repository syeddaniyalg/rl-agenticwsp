import os

OFFLINE_ENVIRONMENT = {"USE_HUB_KERNELS": "NO", "HF_HUB_OFFLINE": "1"}


def main() -> None:
    for key, value in OFFLINE_ENVIRONMENT.items():
        os.environ.setdefault(key, value)
    from kernel.server import main as serve
    serve()


if __name__ == "__main__":
    main()
