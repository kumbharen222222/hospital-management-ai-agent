"""memory.py – mem0 configuration helper (optional standalone usage)"""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def get_memory_client():
    """Return a Mem0 MemoryClient if the API key is set, else None."""
    api_key = os.getenv("MEM0_API_KEY", "")
    if not api_key:
        return None
    try:
        from mem0 import MemoryClient
        return MemoryClient(api_key=api_key)
    except ImportError:
        return None
