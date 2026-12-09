"""复用正式整轮 FE 档案，计算无载相切姿态和同网格的 TE 分解。"""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / 'pyproject.toml').is_file())
sys.path.insert(0, str(PROJECT))

from bevel_gear.generated_model_archive import load_native_model_archives
from bevel_gear.native_case_geometry import write_json
from bevel_gear.native_fe_preparation import extract_native_flank_compacts
from bevel_gear.native_fe_tangency import solve_native_fe_tangency
from bevel_gear.native_results_archive import load_native_cycle_source, load_native_phase_from_cycle
from bevel_gear.native_results_workflow import load_native_workflow_meshes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path, help='已接受整轮有限元档案的摘要')
    parser.add_argument('--output', type=Path, required=True, help='新结果目录')
    parser.add_argument('--phase-indices', type=int, nargs='+', help='要复算的正式相位索引')
    parser.add_argument('--maximum-rotation-rad', type=float, default=.002)
    parser.add_argument('--gap-tolerance-m', type=float, default=1e-9)
    args = parser.parse_args()
    args.output.mkdir(parents=True)

    def progress(event):
        print(json.dumps(event, ensure_ascii=False), flush=True)

    cycle = load_native_cycle_source(args.summary, accepted_phase_indices=args.phase_indices)
    first = load_native_phase_from_cycle(cycle, 0)
    meshes, _ = load_native_workflow_meshes(first)
    models = load_native_model_archives(first['inputs']['workflow_inputs'], first['workflow_root'])
    phases = cycle['inputs']['native_case']['phases']
    offsets = sorted({patch['tooth_offset'] for entry in cycle['_entries']
                      for patch in phases[entry['source_phase_index']]['patches']})
    prepared = SimpleNamespace(models=models, systems={m: SimpleNamespace(mesh=mesh) for m, mesh in meshes.items()})
    compact, extraction = extract_native_flank_compacts(prepared, offsets, progress=progress)
    write_json(args.output / 'flank_extraction.json', extraction)
    del meshes, models, prepared
    gc.collect()

    rows = []
    for i in range(len(cycle['_entries'])):
        phase = first if i == 0 else load_native_phase_from_cycle(cycle, i)
        if phase['mesh_sha256'] != first['mesh_sha256']:
            raise ValueError('所选相位未复用同一原体网格')
        result = phase['result']
        geometry = result['geometry']
        patches = geometry['patches']
        phase_offsets = {p['tooth_offset'] for p in patches}
        selected = {m: {k: teeth[k] for k in phase_offsets} for m, teeth in compact.items()}
        operator = phase['operator_manifest']
        solved = solve_native_fe_tangency(selected, patches, operator['whole_body_R0_frames'],
            reference_follower_angle_rad=operator['generation_reference_follower_angle_rad'],
            driving_angle_rad=phase['driving_angle_rad'], pinion_to_wheel_ratio=geometry['pinion_to_wheel_ratio'],
            loaded_follower_angle_rad=result['loaded_follower_angle_rad'], pinion_torque_nm=geometry['pinion_torque_nm'],
            maximum_rotation_rad=args.maximum_rotation_rad, gap_tolerance_m=args.gap_tolerance_m,
            progress=lambda event: progress(dict(event, phase_index=phase['phase_index'])))
        if not math.isclose(solved['total_loaded_te_rad'], result['total_loaded_te_rad'], abs_tol=1e-14, rel_tol=0.):
            raise ValueError('同网格 TE 分解与原受载角和总 TE 不一致')
        row = dict(phase_index=phase['phase_index'], driving_angle_rad=phase['driving_angle_rad'],
                   loaded_follower_angle_rad=result['loaded_follower_angle_rad'],
                   phase_identity=phase['identity'], **solved)
        write_json(args.output / f'phase_{phase["phase_index"]:04d}.json', row)
        rows.append(row)
    write_json(args.output / 'summary.json', dict(schema='bevel_native_fe_tangency_v1',
        source_summary_sha256=cycle['identity']['source_summary_sha256'], mesh_sha256=first['mesh_sha256'],
        K_assembled=False, loaded_equilibrium_resolved=False, phases=rows))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
