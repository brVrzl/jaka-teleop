from pathlib import Path
import os
_root=Path(os.environ.get("JAKA_PROJECT_ROOT",Path(__file__).resolve().parents[5])).resolve()
__path__.append(str(_root/"src/episode_dataset"))
