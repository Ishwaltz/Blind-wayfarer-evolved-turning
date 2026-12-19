"""Load the unchanged upstream generator from its verified pinned revision."""
from pathlib import Path
import importlib.util
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from upstream import ensure_upstream
path = ensure_upstream() / "maze_generator.py"
spec = importlib.util.spec_from_file_location("pinned_maze_generator", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
plot_recursive_lines = module.plot_recursive_lines
