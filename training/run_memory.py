"""Launcher for training.train_memory.

Spawned workers re-import the main module, so this one imports PyTorch only when run directly.
"""

if __name__ == "__main__":
    from training.train_memory import main
    main()
