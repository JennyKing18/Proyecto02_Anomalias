"""Paquete del proyecto. Al importarlo carga las variables de `.env` (WANDB_API_KEY)."""

from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
