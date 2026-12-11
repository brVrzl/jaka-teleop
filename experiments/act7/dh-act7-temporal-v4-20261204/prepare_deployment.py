from pathlib import Path
import ast,runpy
out=Path(__file__).resolve().parent
runpy.run_path(str(out/'prepare.py'),run_name='prepare_shadow')
s=(out/'capture_shadow.py').read_text(encoding='utf-8')
# The model remains bounded to 60s; this outer recording wrapper includes preparation.
for before, after in (
    ("0 < args.duration_sec <= 60", "0 < args.duration_sec <= 80"),
    ("0 < limit <= 60", "0 < limit <= 80"),
):
    assert s.count(before) == 1, before
    s = s.replace(before, after)
s = s.replace("<=60 seconds", "<=80 seconds")
needle='str(ROOT / "tools/quest_jaka_xrobo_arm.py")'
assert s.count(needle)==1
s=s.replace(needle,'str(Path(__file__).resolve().parent / "act_dh_physical_rollout.py")')
needle='print("CAMERAS_READY SESSION=" + str(session), flush=True)'
assert s.count(needle)==1
s=s.replace(needle,needle+'\n        commands.put({"action":"r", "timestamp_ns":time.monotonic_ns()})')
s=s.replace('"KEYS: r=record s=reviewed-success-and-save f=failure d=discard q=quit; no Enter needed"','"MODEL TEST: video starts automatically; q stops the trial; model controls arm and DH"')
s=s.replace('"Grip release pauses following; it does not finish an episode."','"No Quest control is used in this bounded model trial."')
ast.parse(s);(out/'capture_model.py').write_text(s,encoding='utf-8',newline='\n')
s=(out/'capture_shadow.sh').read_text(encoding='utf-8')
assert s.count('/capture_shadow.py"')==1
s=s.replace('/capture_shadow.py"','/capture_model.py"')
(out/'capture_model.sh').write_text(s,encoding='utf-8',newline='\n')
for f in out.glob('*.py'):ast.parse(f.read_text(encoding='utf-8-sig'))
print('DH7_EXECUTOR_ISOLATED_BUILD=PASS')
