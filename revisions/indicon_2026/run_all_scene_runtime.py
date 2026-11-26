"""Repeat the unchanged fresh-detector timing protocol on all 47 scenes."""
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("fresh_runtime", HERE / "run_fresh_runtime_external.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
weather = lru_cache(maxsize=None)(runtime.scene_weather)
primary = json.loads((ROOT / "experiment/results/stride_r_study_analysis.json").read_text())["records"]["STRIDE_R_PURITY"]
scenes = sorted(r["scene"] for r in primary)
assert len(scenes) == 47 and runtime.torch.cuda.is_available()
schedule = [(scene, repeat) for scene in scenes for repeat in (1, 2)]
random.Random(20261016).shuffle(schedule)
protocol = {"scenes":scenes, "scene_count":47, "frames_per_run":300, "repeats":2,
    "scheduled_order":schedule, "order_seed":20261016, "resolution":[720,405],
    "frame_stride":1, "batch_size":16, "detector_confidence":.25, "detector_input_size":640,
    "parameters":{"width_fraction":.65,"purity":.60,"bins":12,"merge_angle_deg":25},
    "hardware":runtime.torch.cuda.get_device_name(0),
    "timing_includes":"source JPEG reads, resize, detection, association, accumulation, region inference",
    "timing_excludes":"model load, warmup, output export",
    "scope":"first 300 source frames; complete-corpus camera scenes, not complete-clip runtime or independent-camera evaluation"}
(HERE / "runtime_all47_protocol.json").write_text(json.dumps(protocol,indent=2))
model = runtime.YOLO(str(ROOT / "experiment/yolov8n.pt"))
model.predict(runtime.np.zeros((405,720,3),runtime.np.uint8), device=0, imgsz=640, verbose=False)
rows = []
for index, (scene, repeat) in enumerate(schedule,1):
    paths = sorted((runtime.FRAME_ROOT / scene).glob("img*.jpg"))[:300]
    assert len(paths) == 300, scene
    dest = HERE / "FRESH_RUNTIME_ALL47" / f"{scene}_r{repeat}"
    if (dest / "timing.json").is_file():
        record = json.loads((dest / "timing.json").read_text())
    else:
        record = runtime.measure(model,[lambda p=p:runtime.cv2.imread(str(p)) for p in paths],(720,405),dest)
    record.update(scene=scene,weather=weather(scene),repeat=repeat,schedule_position=index)
    rows.append(record)
    (HERE / "fresh_runtime_all47_summary.json").write_text(json.dumps(rows,indent=2))
    print(f"{index}/94 {scene} repeat {repeat}: {record['selected_fps']:.1f} fps",flush=True)
assert len(rows) == 94
print("Completed all 47 scenes, two fresh-detector runs each.",flush=True)
