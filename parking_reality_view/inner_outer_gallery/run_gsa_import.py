from pathlib import Path
import importlib.util
src=Path(__file__).resolve().parent.parent/'gallery_separation_audit/run.py'
spec=importlib.util.spec_from_file_location('gsa_archive_loader',src);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
read,URL,TOTAL,F=mod.read,mod.URL,mod.TOTAL,mod.F

