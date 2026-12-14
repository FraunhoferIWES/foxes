import argparse
import numpy as np
import pandas as pd

import foxes
import foxes.variables as FV


def main(argv=None):
    """Run this tutorial with an explicit argument list or command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-state", type=int, default=240)
    parser.add_argument(
        "-F",
        "--fps",
        help="The frames per second value for the animation",
        type=int,
        default=4,
    )
    parser.add_argument("--debug", help="Switch on wake debugging", action="store_true")
    parser.add_argument(
        "-S",
        "--max_state",
        "--n_states",
        help="Number of states to run from --start-state",
        type=int,
        default=50,
    )
    parser.add_argument(
        "-s",
        "--states",
        help="The timeseries input file (path or static)",
        default="timeseries_3000.csv.gz",
    )
    parser.add_argument(
        "-nt", "--n_turbines", help="The number of turbines", type=int, default=9
    )
    parser.add_argument(
        "-mit", "--max_it", help="Run until maximal iteration", type=int
    )
    parser.add_argument(
        "-b0",
        "--background0",
        help="Use a spatially uniform background",
        action="store_true",
    )
    parser.add_argument(
        "--ref_xy",
        help="Reference x y for an opt-in dynamic background",
        type=float,
        nargs=2,
    )
    speed_options = parser.add_mutually_exclusive_group()
    speed_options.add_argument(
        "-ws0",
        "--fix_ws",
        help="Use the input wind speeds (default)",
        action="store_true",
    )
    speed_options.add_argument(
        "--dynamic_ws",
        help="Apply the dyn_wakes sinusoid to the input wind speeds",
        action="store_true",
    )
    parser.add_argument(
        "-l",
        "--layout",
        help="The wind farm layout file (path or static)",
        default="test_farm_67.csv",
    )
    parser.add_argument(
        "-t",
        "--turbine_file",
        help="The P-ct-curve csv file (path or static)",
        default="NREL-5MW-D126-H90.csv",
    )
    parser.add_argument("-r", "--rotor", help="The rotor model", default="centre")
    parser.add_argument(
        "-p", "--pwakes", help="The partial wakes models", default=None, nargs="+"
    )
    parser.add_argument(
        "-w",
        "--wakes",
        help="The wake models",
        nargs="+",
    )
    parser.add_argument(
        "-wl",
        "--wake_length_km",
        help="The maximal wake length in km (for applicable wake models)",
        type=float,
        default=None,
    )
    parser.add_argument(
        "-f", "--frame", help="The wake frame", default="seq_dyn_wakes_1min"
    )
    parser.add_argument(
        "-m", "--tmodels", help="The turbine models", default=[], nargs="+"
    )
    parser.add_argument(
        "-sl",
        "--show_layout",
        help="Flag for showing layout figure",
        action="store_true",
    )
    parser.add_argument(
        "-V",
        "--variable",
        help="Plot variable",
        default=FV.WS,
    )
    parser.add_argument(
        "-VMAX",
        "--max_variable",
        help="Maximal plot variable",
        default=10,
        type=float,
    )
    parser.add_argument("-e", "--engine", help="The engine", default="NumpyEngine")
    parser.add_argument("-d", "--deflection", help="The wake deflection")
    yaw_options = parser.add_mutually_exclusive_group()
    yaw_options.add_argument(
        "-y",
        "--yawm",
        help="The uniform yaw misalignment in degrees for the first turbine row",
        type=float,
        default=None,
    )
    yaw_options.add_argument(
        "--dynamic_yaw",
        help="Oscillate turbine 1's yaw misalignment by +/-30 degrees",
        action="store_true",
    )
    parser.add_argument(
        "-n", "--n_cpus", help="The number of cpus", default=None, type=int
    )
    parser.add_argument(
        "-c",
        "--chunksize_states",
        help="The chunk size for states",
        default=None,
        type=int,
    )
    parser.add_argument(
        "-C",
        "--chunksize_points",
        help="The chunk size for points",
        default=None,
        type=int,
    )
    parser.add_argument(
        "-nf", "--nofig", help="Do not show figures", action="store_true"
    )
    parser.add_argument(
        "-R",
        "--results",
        help="The calculation result models",
        nargs="+",
        default=["farm_results"],
    )
    parser.add_argument(
        "-o",
        "--outputs",
        help="The post-processing output models (default: state_turbine_plot)",
        nargs="+",
        default=["state_turbine_plot"],
    )
    parser.add_argument(
        "-v",
        "--verbosity",
        type=int,
        default=2,
        help="0 quiet, 1 summary, 2 reports, 3 library progress",
    )
    args = parser.parse_args(argv)
    if args.dynamic_yaw and args.n_turbines < 4:
        parser.error("--dynamic_yaw requires --n_turbines of at least 4")
    N = int(args.n_turbines**0.5)
    if args.verbosity > 0:
        print("Running example: sequential")

    mbook = foxes.models.ModelBook()
    if args.deflection is None:
        args.deflection = "Jimenez" if args.dynamic_yaw else "no_deflection"
    wake_models = args.wakes
    if wake_models is None:
        wake_models = [
            "Bastankhah2014_vector_k004"
            if mbook.wake_deflections[args.deflection].has_uv
            else "Bastankhah2014_linear_lim_k004"
        ]
    turbines = [i for i in (1, 4, 7) if i < N * N] or [0]
    mbook.outputs["state_turbine_plot"] = foxes.models.outputs.StateTurbinePlot(
        turbines=turbines, show=True
    )
    # Keep flow-only output content and settings local to this example.
    for suffix in ("gif", "mp4"):
        mbook.outputs[f"create_turbine_{suffix}"].turbines = turbines
        mbook.outputs[f"create_turbine_{suffix}"].fps = args.fps
        mbook.outputs[f"create_{suffix}"] = foxes.models.outputs.FlowAnimation(
            base_name=f"ani.{suffix}",
            variables=[args.variable],
            fps=args.fps,
            figsize=(6.4, 4.8),
            grid_pars=dict(resolution=10, xmin=-1000, ymin=-1000, xmax=4000, ymax=3000),
            plot_pars=dict(
                vmin=0,
                vmax=args.max_variable,
                levels=None,
                quiver_n=157,
                quiver_pars=dict(scale=0.016, alpha=0.5),
                title=None,
                rotor_color="red",
            ),
            layout_pars=dict(
                title="", annotate=1, anno_delx=-120, anno_dely=-60, alpha=0, s=10
            ),
        )

    if args.show_layout:
        args.outputs.insert(0, "farm_layout")
        mbook.outputs["farm_layout"].parameters["figsize"] = (8, 8)
    # Keep animation diagnostics at the script's verbosity level.
    animations = []
    for name in dict.fromkeys([*args.results, *args.outputs]):
        selected = mbook.outputs[name]
        selected.nofig = args.nofig
        if isinstance(selected, foxes.models.outputs.FlowAnimation):
            selected.verbosity = args.verbosity
            animations.append(name)
        elif not isinstance(selected, foxes.models.outputs.FarmResultsOutput):
            parser.error(
                f"{name}: Sequential examples support farm outputs and animations"
            )

    ttype = foxes.models.turbine_types.PCtFile(args.turbine_file)
    mbook.turbine_types[ttype.name] = ttype

    # Apply schedules before slicing the input so the phase does not shift.
    sdata = pd.read_csv(
        foxes.StaticData().get_file_path(foxes.STATES, args.states),
        index_col=0,
        parse_dates=[0],
    )
    sdata = sdata.rename(
        columns={v.lower(): v for v in ("WS", "WD", "TI", "RHO") if v not in sdata}
    )
    if args.dynamic_ws:
        sdata["WS"] = 5 + 0.3 * np.sin(np.arange(len(sdata)) * 2 * np.pi / 20)
    if (
        args.start_state < 0
        or args.max_state < 1
        or args.start_state + args.max_state > len(sdata)
    ):
        parser.error("--start-state and --max_state must select states in the input")
    states_sel = range(args.start_state, args.start_state + args.max_state)
    ymodels = []
    if args.dynamic_yaw or args.yawm is not None:
        if args.dynamic_yaw:
            phase = np.linspace(0, 10 * np.pi, len(sdata))[states_sel]
            yawm = np.zeros((len(phase), N * N))
            yawm[:, 1] = 30 * np.sin(phase)
        else:
            yawm = np.zeros((1, N * N))
            yawm[:, :N] = args.yawm
        set_yawm = foxes.models.turbine_models.SetFarmVars()
        set_yawm.add_var(FV.YAWM, yawm)
        mbook.turbine_models["set_yawm"] = set_yawm
        ymodels = ["set_yawm", "yawm2yaw"]

    if args.background0 or args.ref_xy is None:
        States = foxes.input.states.Timeseries
        state_pars = {}
    else:
        States = foxes.input.states.OnePointFlowTimeseries
        state_pars = {"ref_xy": args.ref_xy}
        if args.max_state == 1 and len(sdata) > 1:
            i = min(args.start_state, len(sdata) - 2)
            state_pars["dt_min"] = (
                sdata.index[i + 1] - sdata.index[i]
            ).total_seconds() / 60
    states = States(
        data_source=sdata,
        output_vars=[FV.WS, FV.WD, FV.TI, FV.RHO],
        # fixed_vars={FV.WD: 270},
        var2col={FV.WD: "WD", FV.WS: "WS", FV.TI: "TI", FV.RHO: "RHO"},
        states_sel=states_sel,
        **state_pars,
    )

    farm = foxes.WindFarm()
    foxes.input.farm_layout.add_grid(
        farm,
        xy_base=np.array([0.0, 0.0]),
        step_vectors=np.array([[1000.0, 0], [0, 800.0]]),
        steps=(N, N),
        turbine_models=ymodels + args.tmodels + [ttype.name],
        verbosity=max(args.verbosity - 1, 0),
    )

    engine = foxes.Engine.new(
        engine_type=args.engine,
        n_procs=args.n_cpus,
        chunk_size_states=args.chunksize_states,
        chunk_size_points=args.chunksize_points,
        verbosity=max(args.verbosity - 1, 0),
    )

    algo_sequential = foxes.algorithms.Sequential(
        farm,
        states,
        rotor_model=args.rotor,
        wake_models=wake_models,
        wake_frame=args.frame,
        max_wake_length_km=args.wake_length_km,
        wake_deflection=args.deflection,
        partial_wakes=args.pwakes,
        mbook=mbook,
        max_it=args.max_it,
        conv_crit="default" if args.max_it is None else None,
        plugins=[
            foxes.models.seq_plugins.SeqAnimationOutputPlugin(
                animations,
                debug=args.debug,
            )
        ],
        verbosity=max(args.verbosity - 1, 0),
    )

    # run all states sequentially:
    with engine:
        for r in algo_sequential:
            if args.verbosity > 1:
                print(algo_sequential.index)

    # Reuse the accumulated iterator data for collector and farm-only outputs.
    algo_outputs = foxes.algorithms.Downwind(
        farm,
        states,
        wake_models=[],
        mbook=mbook,
        verbosity=max(args.verbosity - 1, 0),
    )
    with engine:
        result_models = [
            mbook.outputs[name]
            for name in args.results
            if not isinstance(mbook.outputs[name], foxes.models.outputs.FlowAnimation)
        ]
        results = algo_outputs.calc_outputs(
            outputs=result_models,
            farm_results=algo_sequential.farm_results,
            ret_dict=True,
        )
        if args.verbosity > 1:
            for key, data in results.items():
                print(f"\n{key}:\n{data}")
        for name in args.outputs:
            output = mbook.outputs[name]
            if isinstance(output, foxes.models.outputs.FlowAnimation):
                continue
            output_results = algo_outputs.calc_outputs(
                outputs=name,
                farm_results=(
                    algo_sequential.farm_results
                    if isinstance(output, foxes.models.outputs.StateTurbinePlot)
                    and not args.nofig
                    else results.get("farm_results")
                ),
                ret_dict=True,
            )
            if args.verbosity > 1:
                for key, data in output_results.items():
                    print(f"\n{key}:\n{data}")


if __name__ == "__main__":
    main()
