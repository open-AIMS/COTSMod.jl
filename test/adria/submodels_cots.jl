using Random
using Test
using ADRIA
using ADRIAinterfaces

import ADRIAinterfaces:
    phases, step!, record!, init_state, log_specs, prepare, load_inputs, submodel_name

"""Implements nothing: everything comes from the no-op defaults."""
struct NoOpMock <: ADRIAinterfaces.Submodel end

"""State of `ShrinkMock`: the number of calls and the last time step seen."""
mutable struct MockState
    nsteps::Int
    last_tstep::Int
end

"""
Reduces all cover by the fraction `frac` at `AfterDisturbances`. A minimal local copy of
`ShrinkMock` in ADRIAinterfaces/test/MockSubmodels.jl (that file is not installed with the
package, so it cannot be included from CI).
"""
struct ShrinkMock <: ADRIAinterfaces.Submodel
    frac::Float64
end

phases(::ShrinkMock) = (ADRIAinterfaces.AfterDisturbances(),)
submodel_name(::ShrinkMock) = :shrink_mock
load_inputs(::ShrinkMock, path::AbstractString) = (; path = String(path))
prepare(::ShrinkMock, ctx::ADRIAinterfaces.SubmodelContext) = (; n_locs = ctx.n_locs)

function log_specs(::ShrinkMock, ctx::ADRIAinterfaces.SubmodelContext)
    return [
        ADRIAinterfaces.LogSpec(:mock_cover, [:timesteps], [ctx.tf]; units = "m2"),
        ADRIAinterfaces.LogSpec(:mock_calls, [:timesteps], [ctx.tf]),
    ]
end

function init_state(
    ::ShrinkMock,
    ::ADRIAinterfaces.SubmodelContext,
    ::NamedTuple,
    ::Random.AbstractRNG,
)::MockState
    return MockState(0, 0)
end

function step!(
    sm::ShrinkMock,
    ::ADRIAinterfaces.AfterDisturbances,
    state::MockState,
    ::ADRIAinterfaces.SubmodelContext,
    view::ADRIAinterfaces.CoralStepView,
    tstep::Int,
    year::Int,
)::Nothing
    c = ADRIAinterfaces.cover(view)
    @inbounds for i in eachindex(c)
        c[i] *= (1.0 - sm.frac)
    end
    state.nsteps += 1
    state.last_tstep = tstep
    return nothing
end

function record!(::ShrinkMock, bufs::NamedTuple, state::MockState, tstep::Int)::Nothing
    bufs.mock_calls[tstep] = state.nsteps
    bufs.mock_cover[tstep] = state.last_tstep
    return nothing
end
@isdefined(with_temp_output_dir) || include(joinpath(@__DIR__, "output_sandbox.jl"))
@isdefined(make_cots_test_package) ||
    include(joinpath(@__DIR__, "io", "cots_test_package.jl"))

@testset "COTS as an attached submodel" begin
    dom = ADRIA.load_domain(TEST_DOMAIN_PATH, "45")
    scens = ADRIA.sample(dom, 4)
    tf = length(dom.env_layer_md.timeframe)

    @testset "COTS runs as an attached submodel through the hooks" begin
        # Only after attaching; then in every scenario of the domain
        dom_c = ADRIA.load_domain(TEST_DOMAIN_PATH, "45")
        ADRIA.attach!(dom_c, COTSMod.adria_model())
        subs = ADRIA.attached_submodels(dom_c)
        @test length(subs) == 1 && subs[1].model isa Ext.CotsSubmodel
        @test isempty(ADRIA.attached_submodels(dom))

        on = with_cots_columns(scens[2:2, :], dom_c)
        res = ADRIA.run_scenario(dom_c, on[1, :])
        @test keys(res.submodel_logs) == (:cots,)
        @test size(res.submodel_logs.cots.pop) == (tf, 3, dom_c.coral_growth.n_locs)
        @test size(res.submodel_logs.cots.condition) == (tf, dom_c.coral_growth.n_locs)
        @test any(!=(0.0), res.submodel_logs.cots.pop)

        # The shared cache reaches the scenario's COTS state
        ps = ADRIA.DataCube(Vector(on[1, :]); factors = names(on))
        caches = ADRIA._prepare_submodels(dom_c)
        @test length(caches) == 1 && !isnothing(caches[1])
        cslots = ADRIA._init_submodels(dom_c, ps, names(on), caches, Random.Xoshiro(1))
        @test length(cslots) == 1 && cslots[1].state.conn === caches[1]

        # The habitable fraction from the context reaches the COTS state
        pc = copy(on)
        pc.cots_per_capita_consumption .= 1.0
        pcs = ADRIA._init_submodels(
            dom_c,
            ADRIA.DataCube(Vector(pc[1, :]); factors = names(pc)),
            names(pc),
            ADRIA._prepare_submodels(dom_c),
            Random.Xoshiro(1),
        )
        @test pcs[1].state.habitable_fraction == Float64.(ADRIA.location_k(dom_c))
    end

    @testset "logs of COTS and an attached submodel, in attach order" begin
        d3 = ADRIA.load_domain(TEST_DOMAIN_PATH, "45")
        ADRIA.attach!(d3, COTSMod.adria_model())
        ADRIA.attach!(d3, ShrinkMock(0.1))
        on = with_cots_columns(scens[2:2, :], d3)
        res = ADRIA.run_scenario(d3, on[1, :])
        @test keys(res.submodel_logs) == (:cots, :shrink_mock)
        @test any(!=(0.0), res.submodel_logs.cots.pop)

        # The reverse attach order gives the reverse order of the logs
        d4 = ADRIA.load_domain(TEST_DOMAIN_PATH, "45")
        ADRIA.attach!(d4, ShrinkMock(0.1))
        ADRIA.attach!(d4, COTSMod.adria_model())
        res4 = ADRIA.run_scenario(d4, with_cots_columns(scens[2:2, :], d4)[1, :])
        @test keys(res4.submodel_logs) == (:shrink_mock, :cots)
    end

    @testset "provenance record of an attached COTS submodel" begin
        d2 = ADRIA.load_domain(TEST_DOMAIN_PATH, "45")
        ADRIA.attach!(d2, NoOpMock())
        ADRIA.attach!(d2, COTSMod.adria_model())
        rec = ADRIA._provenance_record(d2)
        @test [m["name"] for m in rec["models"]] == ["NoOpMock", "cots"]
        cots_rec = rec["models"][end]
        @test cots_rec["name"] == "cots"
        @test endswith(cots_rec["type"], "CotsSubmodel")
        @test cots_rec["version"] == string(pkgversion(COTSMod))
    end

    @testset "COTS provenance is written to the store and read back" begin
        d2 = ADRIA.load_domain(TEST_DOMAIN_PATH, "45")
        ADRIA.attach!(d2, NoOpMock())
        ADRIA.attach!(d2, COTSMod.adria_model())
        on = with_cots_columns(scens[1:1, :], d2)
        rs = with_temp_output_dir(() -> ADRIA.run_scenarios(d2, on, "45"))
        prov = only(ADRIA.provenance(rs))
        @test prov == ADRIA._provenance_record(d2)
        @test prov["models"][end]["name"] == "cots"

        # Null fields of a model that is not a package reload as `nothing`
        mock = prov["models"][1]
        @test mock["name"] == "NoOpMock"
        @test isnothing(mock["version"]) &&
              isnothing(mock["revision"]) &&
              isnothing(mock["tree_hash"])
    end
end
