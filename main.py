"""
石油工程多相流渗流有限元模拟系统
主入口脚本
"""
import argparse
import os
import sys

import yaml

from src.grid_parser import GrdeclParser, create_simple_cartesian_grid
from src.io import CSVWriter, InitialCondition, VTKWriter
from src.solver import (
    BoundaryConditionSet,
    CapillaryPressure,
    FluidProperties,
    IMPESSolver,
    MPICommunicator,
    PeacemanWellModel,
    RelativePermeability,
    WellControl,
    WellType,
)
from src.solver.boundary_conditions import left_boundary, right_boundary
from src.inversion import (
    EnsembleKalmanFilter,
    GradientDescentInverter,
    HistoryData,
    InversionResultExporter,
    InversionVisualizer,
    ObjectiveFunction,
    ParameterVector,
    SensitivityAnalyzer,
    SimulatorWrapper,
)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="石油工程多相流渗流模拟系统")
    parser.add_argument("--config", type=str, help="配置文件路径")
    parser.add_argument("--grid", type=str, help=".grdecl 网格文件路径")
    parser.add_argument("--output", type=str, default="output", help="输出目录")
    parser.add_argument("--visualize", action="store_true", help="运行后显示可视化")
    parser.add_argument("--test", action="store_true", help="使用内置简单网格运行测试")
    parser.add_argument("--five-spot", action="store_true", help="运行五点井网测试案例")
    parser.add_argument("--history-match", action="store_true", help="运行历史拟合（参数反演）")
    parser.add_argument("--history-data", type=str, help="历史生产数据 CSV 文件路径")
    parser.add_argument("--inversion-method", type=str, default="enkf", choices=["enkf", "gradient"], help="反演方法: enkf 或 gradient")
    parser.add_argument("--mpi", action="store_true", help="启用 MPI 并行计算")
    args = parser.parse_args()

    if args.test:
        run_simple_test(args.output, args.mpi)
    elif args.five_spot:
        run_five_spot_test(args.output, args.mpi, args.visualize)
    elif args.history_match:
        run_history_matching(
            args.output,
            args.history_data,
            args.inversion_method,
            args.mpi,
            args.visualize,
        )
    elif args.config:
        config = load_config(args.config)
        if "inversion" in config:
            run_history_matching_from_config(config, args.output, args.mpi, args.visualize)
        else:
            run_from_config(config, args.output, args.mpi, args.visualize)
    elif args.grid:
        run_from_grid(args.grid, args.output, args.mpi, args.visualize)
    else:
        parser.print_help()
        print("\n示例:")
        print("  python main.py --test")
        print("  python main.py --five-spot")
        print("  python main.py --history-match --history-data examples/historical_production.csv")
        print("  python main.py --config examples/inversion_config.yaml")
        print("  python main.py --config examples/config.yaml")
        print("  python main.py --grid examples/simple.grdecl --visualize")
        print("  python main.py --grid examples/simple.grdecl --visualize")


def run_simple_test(output_dir: str, use_mpi: bool = False):
    print("=" * 60)
    print("  石油工程多相流渗流模拟系统 - 简单测试")
    print("=" * 60)

    parallel_comm = MPICommunicator(use_mpi=use_mpi)

    if parallel_comm.is_main_process():
        print(f"  MPI: {'启用' if use_mpi else '串行模式'}")
        print(f"  进程数: {parallel_comm.size}")

    nx, ny, nz = 5, 5, 3
    if parallel_comm.is_main_process():
        print(f"  网格尺寸: {nx} x {ny} x {nz}")

    grid = create_simple_cartesian_grid(nx, ny, nz, dx=10.0, dy=10.0, dz=5.0)
    parallel_comm.setup_domain(grid)

    x_max = nx * 10.0
    bc_set = BoundaryConditionSet()
    bc_set.add_dirichlet(2.0e7, lambda c: left_boundary(c, 0.0))
    bc_set.add_dirichlet(1.0e7, lambda c: right_boundary(c, x_max))

    ic = InitialCondition(grid)
    ic.set_uniform(pressure=1.5e7, water_saturation=0.2)

    fluid = FluidProperties()
    relperm = RelativePermeability()
    capillary = CapillaryPressure()

    dt = 8640.0
    total_time = 100 * 86400.0
    if parallel_comm.is_main_process():
        print(f"  时间步长: {dt:.1f} 秒")
        print(f"  总模拟时间: {total_time / 86400:.1f} 天")

    solver = IMPESSolver(
        grid=grid,
        boundary_conditions=bc_set,
        fluid_properties=fluid,
        relperm=relperm,
        capillary=capillary,
        dt=dt,
        total_time=total_time,
        vtk_output_interval=10,
    )
    solver.parallel_comm = parallel_comm
    solver.initialize(ic)

    if parallel_comm.is_main_process():
        os.makedirs(output_dir, exist_ok=True)
        vtk_writer = VTKWriter(output_dir)
        csv_writer = CSVWriter(output_dir)
        solver.set_output_writers(vtk_writer, csv_writer)
        print(f"  输出目录: {os.path.abspath(output_dir)}")
        print("  开始模拟...")

    solver.run()
    solver.finalize()
    parallel_comm.barrier()

    if parallel_comm.is_main_process():
        print("  模拟完成!")
        print(f"  输出文件保存在: {os.path.abspath(output_dir)}")


def run_five_spot_test(output_dir: str, use_mpi: bool = False, visualize: bool = False):
    print("=" * 60)
    print("  石油工程多相流渗流模拟系统 - 五点井网测试")
    print("=" * 60)

    parallel_comm = MPICommunicator(use_mpi=use_mpi)

    if parallel_comm.is_main_process():
        print(f"  MPI: {'启用' if use_mpi else '串行模式'}")
        print(f"  进程数: {parallel_comm.size}")

    nx, ny, nz = 9, 9, 3
    if parallel_comm.is_main_process():
        print(f"  网格尺寸: {nx} x {ny} x {nz}")
        print("  井网: 五点井网 (中心注水井 + 四角生产井)")

    grid = create_simple_cartesian_grid(nx, ny, nz, dx=10.0, dy=10.0, dz=5.0)
    parallel_comm.setup_domain(grid)

    well_model = PeacemanWellModel(grid)
    well_model.add_well(
        name="INJ-1",
        ijk_indices=[(4, 4, 0), (4, 4, 1), (4, 4, 2)],
        well_type=WellType.INJECTOR,
        control_mode=WellControl.BHP,
        target_value=2.5e7,
        wellbore_radius=0.1,
        skin_factor=0.0,
    )

    corners = [(0, 0), (8, 0), (0, 8), (8, 8)]
    for ci, (i, j) in enumerate(corners):
        well_model.add_well(
            name=f"PROD-{ci+1}",
            ijk_indices=[(i, j, 0), (i, j, 1), (i, j, 2)],
            well_type=WellType.PRODUCER,
            control_mode=WellControl.BHP,
            target_value=5.0e6,
            wellbore_radius=0.1,
            skin_factor=0.0,
        )

    if parallel_comm.is_main_process():
        print(f"  注水井: INJ-1 @ (4,4) BHP = 25 MPa")
        print(f"  生产井: PROD-1 @ (0,0), PROD-2 @ (8,0), PROD-3 @ (0,8), PROD-4 @ (8,8)")
        print(f"  生产井 BHP = 5 MPa")

    bc_set = BoundaryConditionSet()

    ic = InitialCondition(grid)
    ic.set_uniform(pressure=1.5e7, water_saturation=0.2)

    fluid = FluidProperties()
    relperm = RelativePermeability()
    capillary = CapillaryPressure()

    total_time = 100 * 86400.0
    if parallel_comm.is_main_process():
        print(f"  总模拟时间: {total_time / 86400:.1f} 天")
        print(f"  压力下界: p_min = 1e5 Pa")

    solver = IMPESSolver(
        grid=grid,
        boundary_conditions=bc_set,
        fluid_properties=fluid,
        relperm=relperm,
        capillary=capillary,
        well_model=well_model,
        total_time=total_time,
        vtk_output_interval=5,
        p_min=1.0e5,
    )
    solver.parallel_comm = parallel_comm
    solver.initialize(ic)

    if parallel_comm.is_main_process():
        os.makedirs(output_dir, exist_ok=True)
        vtk_writer = VTKWriter(output_dir)
        csv_writer = CSVWriter(output_dir)
        solver.set_output_writers(vtk_writer, csv_writer)
        print(f"  输出目录: {os.path.abspath(output_dir)}")
        print("  开始模拟 (自适应时间步长)...")

    solver.run()
    solver.finalize()
    parallel_comm.barrier()

    if parallel_comm.is_main_process():
        print(f"  模拟完成! 总时间步数: {solver.timestep}")
        if len(solver._dt_history) > 0:
            dt_min = min(solver._dt_history)
            dt_max = max(solver._dt_history)
            print(f"  时间步长范围: {dt_min:.1f} ~ {dt_max:.1f} 秒")
        print(f"  输出文件保存在: {os.path.abspath(output_dir)}")

    if parallel_comm.is_main_process() and visualize:
        run_visualization(output_dir)


def run_from_config(config: dict, output_dir: str, use_mpi: bool = False, visualize: bool = False):
    parallel_comm = MPICommunicator(use_mpi=use_mpi)

    grid_path = config.get("grid", {}).get("file")
    if grid_path and os.path.exists(grid_path):
        parser = GrdeclParser()
        grid = parser.parse(grid_path)
    else:
        nx = config.get("grid", {}).get("nx", 5)
        ny = config.get("grid", {}).get("ny", 5)
        nz = config.get("grid", {}).get("nz", 3)
        dx = config.get("grid", {}).get("dx", 10.0)
        dy = config.get("grid", {}).get("dy", 10.0)
        dz = config.get("grid", {}).get("dz", 5.0)
        grid = create_simple_cartesian_grid(nx, ny, nz, dx, dy, dz)

    parallel_comm.setup_domain(grid)

    bc_set = BoundaryConditionSet()
    bc_config = config.get("boundary_conditions", {})
    p_inj = bc_config.get("injection_pressure", 2.0e7)
    p_prod = bc_config.get("production_pressure", 1.0e7)
    x_max = grid.nx * (grid.get_cell_corners(0, 0, 0)[1][0] - grid.get_cell_corners(0, 0, 0)[0][0])
    bc_set.add_dirichlet(p_inj, lambda c: left_boundary(c, 0.0))
    bc_set.add_dirichlet(p_prod, lambda c: right_boundary(c, x_max))

    ic = InitialCondition(grid)
    ic_config = config.get("initial_conditions", {})
    ic_file = ic_config.get("file")
    if ic_file and os.path.exists(ic_file):
        ic.load_from_file(ic_file)
    else:
        p0 = ic_config.get("pressure", 1.5e7)
        sw0 = ic_config.get("water_saturation", 0.2)
        ic.set_uniform(pressure=p0, water_saturation=sw0)

    fluid = FluidProperties()
    relperm = RelativePermeability()
    capillary = CapillaryPressure()

    time_config = config.get("time", {})
    dt = time_config.get("dt", 8640.0)
    total_time = time_config.get("total_days", 100) * 86400.0
    output_interval = time_config.get("output_interval", 10)

    solver = IMPESSolver(
        grid=grid,
        boundary_conditions=bc_set,
        fluid_properties=fluid,
        relperm=relperm,
        capillary=capillary,
        dt=dt,
        total_time=total_time,
        vtk_output_interval=output_interval,
    )
    solver.parallel_comm = parallel_comm
    solver.initialize(ic)

    if parallel_comm.is_main_process():
        os.makedirs(output_dir, exist_ok=True)
        vtk_writer = VTKWriter(output_dir)
        csv_writer = CSVWriter(output_dir)
        solver.set_output_writers(vtk_writer, csv_writer)

    solver.run()
    solver.finalize()
    parallel_comm.barrier()

    if parallel_comm.is_main_process() and visualize:
        run_visualization(output_dir)


def run_from_grid(grid_path: str, output_dir: str, use_mpi: bool = False, visualize: bool = False):
    parallel_comm = MPICommunicator(use_mpi=use_mpi)

    parser = GrdeclParser()
    grid = parser.parse(grid_path)
    parallel_comm.setup_domain(grid)

    bc_set = BoundaryConditionSet()
    centroids = grid.get_cell_centroids()
    x_min = centroids[:, 0].min()
    x_max = centroids[:, 0].max()
    bc_set.add_dirichlet(2.0e7, lambda c, x=x_min: abs(c[0] - x) < 1e-6)
    bc_set.add_dirichlet(1.0e7, lambda c, x=x_max: abs(c[0] - x) < 1e-6)

    ic = InitialCondition(grid)
    ic.set_uniform(pressure=1.5e7, water_saturation=0.2)

    solver = IMPESSolver(
        grid=grid,
        boundary_conditions=bc_set,
        dt=8640.0,
        total_time=100 * 86400.0,
        vtk_output_interval=10,
    )
    solver.parallel_comm = parallel_comm
    solver.initialize(ic)

    if parallel_comm.is_main_process():
        os.makedirs(output_dir, exist_ok=True)
        vtk_writer = VTKWriter(output_dir)
        csv_writer = CSVWriter(output_dir)
        solver.set_output_writers(vtk_writer, csv_writer)

    solver.run()
    solver.finalize()
    parallel_comm.barrier()

    if parallel_comm.is_main_process() and visualize:
        run_visualization(output_dir)


def run_visualization(output_dir: str):
    try:
        from src.visualizer import ReservoirViewer
        import pyvista as pv

        vtu_files = sorted([
            f for f in os.listdir(output_dir) if f.endswith(".vtu")
        ])
        if not vtu_files:
            print("没有找到 VTU 文件用于可视化")
            return

        latest_vtu = os.path.join(output_dir, vtu_files[-1])
        viewer = ReservoirViewer()
        viewer.load_vtu(latest_vtu)
        viewer.set_background("white")
        viewer.show_axes()
        viewer.show_grid_lines()
        viewer.show_water_saturation()
        viewer.add_slice_widget()
        viewer.show(title="油藏多相流模拟结果")
    except ImportError as e:
        print(f"可视化需要 PyVista: {e}")


def run_history_matching(
    output_dir: str,
    history_data_file: Optional[str],
    method: str = "enkf",
    use_mpi: bool = False,
    visualize: bool = False,
):
    print("=" * 70)
    print("  石油工程油藏历史拟合系统 (History Matching)")
    print("=" * 70)

    parallel_comm = MPICommunicator(use_mpi=use_mpi)

    if not parallel_comm.is_main_process():
        return

    nx, ny, nz = 7, 7, 3
    dx, dy, dz = 15.0, 15.0, 8.0

    print(f"  网格尺寸: {nx} x {ny} x {nz}")
    print(f"  反演方法: {'集合卡尔曼滤波 (EnKF)' if method == 'enkf' else '梯度下降法'}")

    grid = create_simple_cartesian_grid(nx, ny, nz, dx, dy, dz)

    well_model = PeacemanWellModel(grid)
    well_model.add_well("INJ-1", [(3, 3, 0), (3, 3, 1), (3, 3, 2)], WellType.INJECTOR, WellControl.BHP, 2.5e7)
    for ci, (i, j) in enumerate([(0, 0), (6, 0), (0, 6), (6, 6)]):
        well_model.add_well(f"PROD-{ci+1}", [(i, j, 0), (i, j, 1), (i, j, 2)], WellType.PRODUCER, WellControl.BHP, 5.0e6)

    history_data = HistoryData()
    if history_data_file and os.path.exists(history_data_file):
        print(f"  加载历史数据: {history_data_file}")
        history_data.load_from_csv(history_data_file)
    else:
        print("  警告: 未找到历史数据文件，使用合成数据")
        history_data = _create_synthetic_history_data()

    print(f"  观测井数: {len(history_data.well_names)}")
    for wn in history_data.well_names:
        data = history_data.get_well_data(wn)
        print(f"    - {wn}: {len(data)} 个观测点")

    bc_set = BoundaryConditionSet()
    ic = InitialCondition(grid)
    ic.set_uniform(pressure=1.5e7, water_saturation=0.2)

    fluid = FluidProperties()
    relperm = RelativePermeability()
    capillary = CapillaryPressure()
    total_time = 100 * 86400.0

    simulator = SimulatorWrapper(
        grid_template=grid,
        boundary_conditions=bc_set,
        initial_condition=ic,
        well_model=well_model,
        total_time=total_time,
        fluid_properties=fluid,
        relperm=relperm,
        capillary=capillary,
    )

    objective = ObjectiveFunction(history_data, oil_weight=1.0, water_weight=1.0, regularization_weight=1e-8)

    initial_params = ParameterVector.from_grid(grid)
    visualizer = InversionVisualizer(grid, save_dir=output_dir)

    def callback(iteration, params, error, gradient=None):
        print(f"  迭代 {iteration + 1}: 目标函数 = {error:.6e}")
        visualizer.add_iteration_data(error)

    print("\n  开始反演...")
    if method == "enkf":
        inverter = EnsembleKalmanFilter(
            simulator=simulator,
            objective=objective,
            initial_parameters=initial_params,
            ensemble_size=20,
            max_iterations=10,
            prior_std_porosity=0.03,
            prior_std_permeability=50.0,
        )
        result_params = inverter.run(callback=lambda it, p, e: callback(it, p, e))
        param_std = inverter.get_parameter_std()
    else:
        inverter = GradientDescentInverter(
            simulator=simulator,
            objective=objective,
            initial_parameters=initial_params,
            learning_rate=0.05,
            max_iterations=15,
        )
        result_params = inverter.run(callback=callback)
        param_std = None

    print("\n  反演完成，进行敏感性分析...")
    sensitivity = SensitivityAnalyzer(grid, initial_params, result_params, param_std)

    print("  生成可视化报告...")
    os.makedirs(output_dir, exist_ok=True)
    sim_oil, sim_water = simulator.run_and_get_production(result_params)
    visualizer.plot_all(history_data, initial_params, result_params, sensitivity, sim_oil, sim_water)
    visualizer.create_summary_report(
        visualizer.error_history[0] if visualizer.error_history else 0.0,
        visualizer.error_history[-1] if visualizer.error_history else 0.0,
    )

    print("  导出反演结果...")
    exporter = InversionResultExporter(grid, result_params, sensitivity)
    grdecl_path = os.path.join(output_dir, "inverted_grid.grdecl")
    exporter.export_grdecl(grdecl_path)
    csv_path = os.path.join(output_dir, "inverted_parameters.csv")
    exporter.export_parameter_csv(csv_path)
    report_path = os.path.join(output_dir, "sensitivity_report.txt")
    sensitivity.export_sensitivity_report(report_path, top_n=20)

    print("\n" + "=" * 70)
    print("  历史拟合完成!")
    print(f"  结果目录: {os.path.abspath(output_dir)}")
    print(f"    - 更新后的网格: {grdecl_path}")
    print(f"    - 参数 CSV: {csv_path}")
    print(f"    - 敏感性报告: {report_path}")
    print(f"    - 误差曲线: {os.path.join(output_dir, 'error_curve.png')}")
    print("=" * 70)

    if visualize:
        print("  显示结果可视化...")
        for k in range(grid.nz):
            visualizer.plot_sensitivity_heatmap_2d(sensitivity, layer_k=k, show=True)


def run_history_matching_from_config(
    config: dict,
    output_dir: str,
    use_mpi: bool = False,
    visualize: bool = False,
):
    grid_config = config.get("grid", {})
    nx = grid_config.get("nx", 7)
    ny = grid_config.get("ny", 7)
    nz = grid_config.get("nz", 3)
    dx = grid_config.get("dx", 15.0)
    dy = grid_config.get("dy", 15.0)
    dz = grid_config.get("dz", 8.0)
    grid = create_simple_cartesian_grid(nx, ny, nz, dx, dy, dz)

    well_model = PeacemanWellModel(grid)
    wells_config = config.get("wells", {})
    inj = wells_config.get("injector", {})
    if inj:
        well_model.add_well(
            inj.get("name", "INJ-1"),
            [tuple(x) for x in inj.get("ijk", [])],
            WellType.INJECTOR,
            WellControl.BHP,
            inj.get("value", 2.5e7),
        )
    for prod in wells_config.get("producers", []):
        well_model.add_well(
            prod.get("name", "PROD"),
            [tuple(x) for x in prod.get("ijk", [])],
            WellType.PRODUCER,
            WellControl.BHP,
            prod.get("value", 5.0e6),
        )

    history_data = HistoryData()
    inv_config = config.get("inversion", {})
    hist_file = inv_config.get("history_data_file")
    if hist_file and os.path.exists(hist_file):
        history_data.load_from_csv(hist_file)
    else:
        history_data = _create_synthetic_history_data()

    ic_config = config.get("initial_conditions", {})
    ic = InitialCondition(grid)
    ic.set_uniform(pressure=ic_config.get("pressure", 1.5e7), water_saturation=ic_config.get("water_saturation", 0.2))

    time_config = config.get("time", {})
    total_time = time_config.get("total_days", 100) * 86400.0
    output_interval = time_config.get("output_interval", 10)

    simulator = SimulatorWrapper(
        grid_template=grid,
        boundary_conditions=BoundaryConditionSet(),
        initial_condition=ic,
        well_model=well_model,
        total_time=total_time,
    )

    objective = ObjectiveFunction(history_data)
    initial_params = ParameterVector.from_grid(grid)
    method = inv_config.get("method", "enkf")

    visualizer = InversionVisualizer(grid, save_dir=output_dir)

    def callback(iteration, params, error, gradient=None):
        print(f"  Iter {iteration + 1}: Error = {error:.6e}")
        visualizer.add_iteration_data(error)

    if method == "enkf":
        inverter = EnsembleKalmanFilter(
            simulator=simulator,
            objective=objective,
            initial_parameters=initial_params,
            ensemble_size=inv_config.get("ensemble_size", 30),
            max_iterations=inv_config.get("max_iterations", 15),
            prior_std_porosity=inv_config.get("prior_std_porosity", 0.03),
            prior_std_permeability=inv_config.get("prior_std_permeability", 50.0),
        )
        result_params = inverter.run(callback=lambda it, p, e: callback(it, p, e))
        param_std = inverter.get_parameter_std()
    else:
        inverter = GradientDescentInverter(
            simulator=simulator,
            objective=objective,
            initial_parameters=initial_params,
            max_iterations=inv_config.get("max_iterations", 15),
        )
        result_params = inverter.run(callback=callback)
        param_std = None

    sensitivity = SensitivityAnalyzer(grid, initial_params, result_params, param_std)
    os.makedirs(output_dir, exist_ok=True)
    sim_oil, sim_water = simulator.run_and_get_production(result_params)
    visualizer.plot_all(history_data, initial_params, result_params, sensitivity, sim_oil, sim_water)
    exporter = InversionResultExporter(grid, result_params, sensitivity)
    exporter.export_grdecl(os.path.join(output_dir, "inverted_grid.grdecl"))
    exporter.export_parameter_csv(os.path.join(output_dir, "inverted_parameters.csv"))
    sensitivity.export_sensitivity_report(os.path.join(output_dir, "sensitivity_report.txt"))


def _create_synthetic_history_data() -> HistoryData:
    from src.inversion.history_data import ProductionDataPoint
    hd = HistoryData()
    for day in [0, 1, 5, 10, 20, 30, 50, 80, 100]:
        hd.data_points.append(ProductionDataPoint(
            time=day * 86400.0,
            well_name="PROD-1",
            oil_rate=max(0.0001, 0.005 * (1.0 - 0.008 * day)),
            water_rate=0.0001 + 0.00008 * day,
        ))
        hd.data_points.append(ProductionDataPoint(
            time=day * 86400.0,
            well_name="PROD-2",
            oil_rate=max(0.0001, 0.0045 * (1.0 - 0.009 * day)),
            water_rate=0.0001 + 0.00007 * day,
        ))
    hd.well_names = ["PROD-1", "PROD-2"]
    return hd


if __name__ == "__main__":
    main()
