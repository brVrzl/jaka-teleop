from pathlib import Path
import ast,os,re
out=Path(__file__).resolve().parent
root=Path(os.environ.get('JAKA_PROJECT_ROOT',out.parents[2])).resolve()
pkg=out/'overlay/episode_dataset';pkg.mkdir(parents=True,exist_ok=True)
(pkg/'__init__.py').write_text('from pathlib import Path\nimport os\n_root=Path(os.environ.get("JAKA_PROJECT_ROOT",Path(__file__).resolve().parents[5])).resolve()\n__path__.append(str(_root/"src/episode_dataset"))\n',encoding='utf-8',newline='\n')
s=(root/'src/episode_dataset/dh_collection.py').read_text(encoding='utf-8')
needle='        while not stop.is_set():\n'
assert s.count(needle)==1
s=s.replace(needle,"        from shadow_tap import Tap\n        tap = Tap(os.environ['ACT7_SHADOW_DIR'])\n"+needle)
needle='            stop.wait(0.001)'
assert s.count(needle)==1
s=s.replace(needle,"            tap.offer(cameras, root / 'control')\n"+needle)
ast.parse(s);(pkg/'dh_collection.py').write_text(s,encoding='utf-8',newline='\n')
s=(root/'tools/quest_jaka_collect_dh_easy_ready.py').read_text(encoding='utf-8')
s,n=re.subn(r'^ROOT =.*$', 'ROOT = Path(os.environ.get("JAKA_PROJECT_ROOT", Path(__file__).resolve().parents[3])).resolve()',s,flags=re.M)
assert n==1,'capture source must declare one project root'
needle='sys.path.insert(0, str(ROOT / "src"))'
assert s.count(needle)==1
s=s.replace(needle,needle+'\nsys.path.insert(0, str(ROOT / "tools"))\nsys.path.insert(0, str(Path(__file__).resolve().parent / "overlay"))\nsys.path.insert(0, str(Path(__file__).resolve().parent))')
ast.parse(s);(out/'capture_shadow.py').write_text(s,encoding='utf-8',newline='\n')
s=(root/'scripts/run_capture_easy_ready_once.sh').read_text(encoding='utf-8')
s,n=re.subn(r'^ROOT=.*$', 'ROOT="${JAKA_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"',s,flags=re.M)
assert n==1,'capture launcher must declare one project root'
s,n=re.subn(r'^PY=.*$', 'PY="${PYTHON:-python3}"',s,flags=re.M)
assert n==1,'capture launcher must declare one Python interpreter'
needle='"$PY" tools/quest_jaka_collect_dh_easy_ready.py'
assert s.count(needle)==1
s=s.replace(needle,'"$PY" "$(dirname "${BASH_SOURCE[0]}")/capture_shadow.py"')
(out/'capture_shadow.sh').write_text(s,encoding='utf-8',newline='\n')
for f in out.glob('*.py'):ast.parse(f.read_text(encoding='utf-8-sig'))
print('SHADOW_ISOLATED_BUILD=PASS BASELINE_FILES_WRITTEN=0')
