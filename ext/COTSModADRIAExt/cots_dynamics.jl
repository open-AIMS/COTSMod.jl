# ADRIA adapter for the crown-of-thorns starfish (COTS) submodel in COTSMod.jl.
#
# ADRIA owns the parameter table, domain wiring, coral-cover tensors, result logging and
# scenario timing. COTSMod owns the COTS state transition, predation, larval dispersal and
# initialisation. Units follow COTSMod: COTS densities are COTS ha^-1.

"""
    cots_runtime_params(params::NamedTuple)::COTSMod.COTSParams

Build COTSMod's runtime parameters from the factor values the run loop hands to the
submodel (`parameters`, by name), following `COTS_PARAM_MAP`. Mechanisms that are not exposed as factors
keep COTSMod's defaults (off).
"""
function cots_runtime_params(params::NamedTuple)::COTSMod.COTSParams
    return _cots_runtime_params(factor -> getproperty(params, factor))
end

"""
    _cots_runtime_params(factor_value)

Build `COTSMod.COTSParams` from `factor_value(factor)`, which returns the value of each COTS
factor.
"""
function _cots_runtime_params(factor_value)::COTSMod.COTSParams
    kwargs = (
        field => _cots_param_value(factor, factor_value(factor))
        for (factor, field) in pairs(COTS_PARAM_MAP)
    )
    return COTSMod.COTSParams(; kwargs...)
end

"""
Declared kind of each COTS parameter (`:real`, `:bool`, `:integer`, ...), by name.
"""
const COTS_PARAM_KINDS = Dict{Symbol,Symbol}(s.name => s.kind for s in COTS_PARAM_SPECS)

# Convert a factor value to the type COTSMod expects, from the factor's declared kind
function _cots_param_value(factor::Symbol, val)
    kind = COTS_PARAM_KINDS[factor]
    kind in (:bool, :categorical) && return val == 1
    kind == :integer && return round(Int, val)
    return Float64(val)
end

"""
    check_cots_settings(inputs::CotsInputs, separated::Bool, conn_mode::Integer, outbreak_production::Real)

Throw an `ArgumentError` when a scenario asks for something the domain's
`inputs` cannot supply.
"""
function check_cots_settings(
    inputs::CotsInputs, separated::Bool, conn_mode::Integer, outbreak_production::Real
)::Nothing
    forcing = inputs.reef_forcing
    (separated || conn_mode != 0) && isnothing(forcing) &&
        throw(
            ArgumentError(
                "Separated recruitment and annual larval connectivity need annual reef " *
                "connectivity in the data package (cots_connectivity/annual_forcing/)"
            )
        )
    outbreak_production > 0.0 && !separated &&
        throw(ArgumentError("External outbreak supply needs separated recruitment"))
    outbreak_production > 0.0 && isempty(forcing.outbreak_years) &&
        throw(
            ArgumentError(
                "External outbreak supply needs an outbreak boundary in the data package"
            )
        )
    return nothing
end

"""
    CotsSubmodel()

The crown-of-thorns starfish (COTS) model of COTSMod.jl as an `ADRIAinterfaces.Submodel`.
Attach it with `attach!`; it then runs in every scenario of the domain. Its factors are
`COTS_PARAM_SPECS`, its inputs those of the data package (`CotsInputs`), and its logs the
`pop` and `condition` logs of the `cots` group (`cots_group_log_specs`).

COTS acts at the `AfterDisturbances` phase: grazing reduces coral cover, then larvae
disperse between locations and arrive from outside the domain.
"""
struct CotsSubmodel <: ADRIAinterfaces.Submodel end

ADRIAinterfaces.submodel_name(::CotsSubmodel)::Symbol = COTS_LOG_GROUP
ADRIAinterfaces.phases(::CotsSubmodel)::Tuple = (ADRIAinterfaces.AfterDisturbances(),)
ADRIAinterfaces.parameters(::CotsSubmodel)::Vector{ADRIAinterfaces.ParamSpec} =
    COTS_PARAM_SPECS

"""
    ADRIAinterfaces.load_inputs(::CotsSubmodel, dpkg_path, info)

Load the COTS inputs of the data package at `dpkg_path` for the domain described by `info`.
"""
function ADRIAinterfaces.load_inputs(
    ::CotsSubmodel, dpkg_path::AbstractString, info::ADRIAinterfaces.DomainInfo
)::CotsInputs
    return load_cots_inputs(String(dpkg_path), info.loc_ids, info.timeframe)
end

"""
    ADRIAinterfaces.validate(::CotsSubmodel, inputs::CotsInputs, scens)::Nothing

Check every scenario in `scens` against the `inputs` the domain provides (see
[`check_cots_settings`](@ref)), so a bad setting fails before any scenario runs.
"""
function ADRIAinterfaces.validate(::CotsSubmodel, inputs::CotsInputs, scens)::Nothing
    for (i, row) in enumerate(eachrow(scens))
        try
            check_cots_settings(
                inputs,
                row.cots_separated_recruitment == 1,
                round(Int64, row.cots_larval_conn_mode),
                row.cots_external_outbreak_production
            )
        catch err
            err isa ArgumentError || rethrow()
            throw(ArgumentError("Scenario $i: $(err.msg)"))
        end
    end
    return nothing
end

"""
    ADRIAinterfaces.prepare(::CotsSubmodel, ctx)::SparseMatrixCSC{Float64,Int64}

The source-to-sink connectivity used for COTS larval dispersal as a sparse matrix, built
once per run and shared by all scenarios: the data package's `cots_connectivity/` when it
has one (see `CotsInputs`), else the coral connectivity.
"""
function ADRIAinterfaces.prepare(
    ::CotsSubmodel, ctx::ADRIAinterfaces.SubmodelContext{CotsInputs}
)::SparseMatrixCSC{Float64,Int64}
    conn = ctx.inputs.conn
    return sparse(isnothing(conn) ? ctx.connectivity : conn)
end

"""
Per-scenario state of [`CotsSubmodel`](@ref): the COTSMod population of every location, the
prey map and the settings read from the scenario's COTS factors.
"""
struct CotsState
    models::COTSMod.COTSState
    prey_map::COTSMod.COTSPreyMap
    conn::SparseMatrixCSC{Float64,Int64}
    inputs::CotsInputs
    separated::Bool
    conn_mode::Int64
    streams::ADRIAinterfaces.SubmodelStreams
    outbreak_production::Float64
    mean_reef_conn::Union{Nothing,Matrix{Float64}}
    habitable_fraction::Union{Nothing,Vector{Float64}}
end

"""
    ADRIAinterfaces.init_state(::CotsSubmodel, ctx, params::NamedTuple, rng)::CotsState

Initialise the COTS state for one scenario from its COTS factors (`params`).

The initially seeded locations are chosen with keyed uniforms from `ctx.streams`
([`seeded_locations`](@ref)), so they are the same on every Julia version; the `rng` argument
is not used. The annual-matrix draws of larval connectivity mode 2 use the same keyed streams
(`state.streams`), so they follow the scenario `rng_seed` like the rest of the scenario.
"""
function ADRIAinterfaces.init_state(
    ::CotsSubmodel, ctx::ADRIAinterfaces.SubmodelContext{CotsInputs}, params::NamedTuple,
    rng::AbstractRNG
)::CotsState
    isnothing(ctx.cache) &&
        throw(
            ArgumentError(
                "COTS cache not prepared: `_prepare_submodels` was not called for the domain"
            )
        )
    inputs = ctx.inputs
    separated::Bool = params.cots_separated_recruitment == 1
    conn_mode = round(Int64, params.cots_larval_conn_mode)
    outbreak_production::Float64 = params.cots_external_outbreak_production
    check_cots_settings(inputs, separated, conn_mode, outbreak_production)

    models = COTSMod.initialize_cots(
        ctx.n_locs, cots_runtime_params(params);
        seed_locs=seeded_locations(ctx.streams, ctx.n_locs)
    )
    if !isnothing(inputs.initial_state)
        COTSMod.set_cots_state!(
            models, params.cots_initial_state_scale .* inputs.initial_state
        )
    end

    forcing = inputs.reef_forcing
    # Reef connectivity averaged over the annual matrices (larval connectivity mode 0)
    mean_reef_conn =
        separated && conn_mode == 0 ?
        reduce(+, forcing.reef_connectivity) ./ length(forcing.reef_connectivity) :
        nothing
    # Per-capita grazing converts adults per hectare into habitable-cover fractions
    habitable_fraction =
        params.cots_per_capita_consumption == 1 ? ctx.habitable_fraction : nothing

    return CotsState(
        models,
        # Fast prey: the three Acropora groups; slow prey: the two massive groups
        COTSMod.COTSPreyMap([1, 2, 3], [4, 5]),
        ctx.cache,
        inputs,
        separated,
        conn_mode,
        ctx.streams,
        outbreak_production,
        mean_reef_conn,
        habitable_fraction
    )
end

"""
    ADRIAinterfaces.log_specs(::CotsSubmodel, ctx)::Vector{LogSpec}

The COTS logs (see [`cots_group_log_specs`](@ref)), sized to the run's timeframe and
locations.
"""
function ADRIAinterfaces.log_specs(
    ::CotsSubmodel, ctx::ADRIAinterfaces.SubmodelContext
)::Vector{ADRIAinterfaces.LogSpec}
    return cots_group_log_specs(ctx.tf, ctx.n_locs)
end

"""
    ADRIAinterfaces.step!(
        ::CotsSubmodel, ::AfterDisturbances, state, ctx, view, tstep, year
    )

Advance the COTS population one year and apply its grazing to the cover in `view`.
"""
function ADRIAinterfaces.step!(
    ::CotsSubmodel, ::ADRIAinterfaces.AfterDisturbances, state::CotsState,
    ::ADRIAinterfaces.SubmodelContext, view::ADRIAinterfaces.CoralStepView, tstep::Int,
    year::Int
)::Nothing
    return cots_step!(state, ADRIAinterfaces.cover(view), tstep, year)
end

"""
    ADRIAinterfaces.record!(::CotsSubmodel, bufs, state::CotsState, tstep::Int)::Nothing

Record each location's COTS densities (`bufs.pop`, timesteps x 3 x locations) and body
condition (`bufs.condition`, timesteps x locations) for `tstep`.
"""
function ADRIAinterfaces.record!(
    ::CotsSubmodel, bufs::NamedTuple, state::CotsState, tstep::Int
)::Nothing
    for (loc, model) in enumerate(state.models)
        bufs.pop[tstep, :, loc] .= model.N
        bufs.condition[tstep, loc] = model.body_condition
    end
    return nothing
end

"""
    cots_step!(cots::CotsState, coral_cover, tstep::Int64, year::Int64)

Advance COTS one year: grazing on `coral_cover` (groups x sizes x locations), then larval
dispersal between locations and larvae arriving from outside the domain. `tstep` is the
timestep index and `year` its calendar year.
"""
function cots_step!(
    cots::CotsState, coral_cover::AbstractArray{Float64,3}, tstep::Int64, year::Int64
)::Nothing
    models = cots.models
    forcing = cots.inputs.reef_forcing

    COTSMod.apply_predation!(
        coral_cover, models, cots.prey_map; habitable_fraction=cots.habitable_fraction
    )
    if cots.separated
        isnothing(cots.inputs.larval_survival) || COTSMod.scale_larval_production!(
            models, @view(cots.inputs.larval_survival[tstep, :])
        )
        isnothing(cots.inputs.settlement_modifier) ||
            COTSMod.scale_settlement!(models, cots.inputs.settlement_modifier)
    end

    forcing_idx = 0  # 0 = no annual matrix in use
    if cots.conn_mode == 0 && !cots.separated
        COTSMod.disperse_larvae!(models, cots.conn)
    elseif cots.conn_mode == 0
        COTSMod.disperse_larvae_by_reef!(
            models, cots.mean_reef_conn, forcing.site_to_reef;
            reef_areas=forcing.reef_habitable_area_ha
        )
    else
        forcing_idx = larval_conn_index(
            forcing, tstep - 1, cots.conn_mode, cots.streams
        )
        COTSMod.disperse_larvae_by_reef!(
            models, forcing.reef_connectivity[forcing_idx], forcing.site_to_reef;
            reef_areas=cots.separated ? forcing.reef_habitable_area_ha : nothing
        )
    end

    if cots.outbreak_production > 0.0
        # The supply is passed as both the potential and the pelagic (post-survival)
        # supply, so pelagic survival is not applied again
        supply = outbreak_supply_by_location(
            forcing, forcing_idx, year, cots.outbreak_production
        )
        COTSMod.apply_external_larval_supply!(models, supply, supply)
    end
    return nothing
end

"""
    cots_log_specs(tf::Int, n_locs::Int)::Vector{LogSpec}

The output logs of the COTS submodel, as `LogSpec`s: `cots_pop_log` (COTS density by age
class, per hectare) and `cots_condition_log` (body condition). In a result set they are
`rs.logs.cots.pop` and `rs.logs.cots.condition`, stored as `logs/cots/pop` and
`logs/cots/condition` (see `COTS_LOG_NAMES` and [`cots_group_log_specs`](@ref)).
`CotsSubmodel` declares these as its `log_specs`.
"""
function cots_log_specs(tf::Int, n_locs::Int)::Vector{ADRIAinterfaces.LogSpec}
    return [
        ADRIAinterfaces.LogSpec(
            :cots_pop_log, [:timesteps, :age_class, :locations], [tf, 3, n_locs];
            labels=Dict(:age_class => ["recruits", "juveniles", "adults"]),
            units="COTS ha^-1"
        ),
        ADRIAinterfaces.LogSpec(
            :cots_condition_log, [:timesteps, :locations], [tf, n_locs]
        )
    ]
end

"""
Group of the COTS logs in a result set (`rs.logs.cots`).
"""
const COTS_LOG_GROUP = :cots

"""
Where the COTS logs live in the `cots` group of a result set, with the model prefix dropped
from the log names (`rs.logs.cots.pop`). This is the explicit mapping from the `LogSpec`
names of `cots_log_specs` to the names in the group. Result sets stored before logs were
grouped hold the arrays flat under the `LogSpec` names (`cots_pop_log`); they load through
the same mapping.
"""
const COTS_LOG_NAMES = (cots_pop_log=:pop, cots_condition_log=:condition)

"""
    cots_group_log_specs(tf::Int, n_locs::Int)::Vector{LogSpec}

[`cots_log_specs`](@ref) with the names the logs have in the `cots` group of a result set,
as given by `COTS_LOG_NAMES` (`pop`, `condition`). These are the logs [`CotsSubmodel`](@ref)
declares.
"""
function cots_group_log_specs(tf::Int, n_locs::Int)::Vector{ADRIAinterfaces.LogSpec}
    return [
        ADRIAinterfaces.LogSpec(
            COTS_LOG_NAMES[s.name], s.dims, s.size;
            labels=s.labels, units=s.units, description=s.description
        ) for s in cots_log_specs(tf, n_locs)
    ]
end

"""
Third key index of the annual-matrix draws of larval connectivity mode 2, so they never share a
key with the draws of [`seeded_locations`](@ref) (third index 0).
"""
const CONN_DRAW = 1

"""
    seeded_locations(
        streams::ADRIAinterfaces.SubmodelStreams, n_locs::Int; outbreak_fraction::Float64=0.25
    )::Set{Int}

The locations that start with COTS: the `max(1, round(Int, n_locs * outbreak_fraction))`
locations with the smallest keyed uniform `unit_uniform(streams, 0, loc)`. Unlike `randperm`
this gives the same set on every Julia version, whatever else was drawn before.
"""
function seeded_locations(
    streams::ADRIAinterfaces.SubmodelStreams, n_locs::Int;
    outbreak_fraction::Float64=0.25
)::Set{Int}
    n_seeded::Int = clamp(max(1, round(Int, n_locs * outbreak_fraction)), 0, n_locs)
    u = [ADRIAinterfaces.unit_uniform(streams, 0, loc) for loc in 1:n_locs]
    return Set{Int}(partialsortperm(u, 1:n_seeded))
end

"""
    larval_conn_index(
        forcing::CotsReefForcing, timestep::Int, mode::Int,
        streams::ADRIAinterfaces.SubmodelStreams
    )::Int

Index of the annual reef matrix used at `timestep`: in turn (`mode` 1) or drawn (`mode` 2)
from the keyed uniform `(timestep, 0, CONN_DRAW)` of the submodel's `streams`. (`cots_step!`
passes `tstep - 1` as `timestep`, which is at least 1 because ADRIA steps from timestep 2.)
The draw is a
function of the scenario `rng_seed` and `timestep` alone: it does not depend on other random
numbers, on the order of hooks or on the Julia version, and a counterfactual and its
intervention scenarios (same `rng_seed`) draw the same sequence.
"""
function larval_conn_index(
    forcing::CotsReefForcing, timestep::Int, mode::Int,
    streams::ADRIAinterfaces.SubmodelStreams
)::Int
    n::Int = length(forcing.years)
    mode == 1 && return mod1(timestep, n)
    if mode == 2
        u = ADRIAinterfaces.unit_uniform(streams, timestep, 0, CONN_DRAW)
        return min(n, floor(Int, u * n) + 1)
    end
    throw(ArgumentError("Larval connectivity mode must be 1 or 2 for annual matrices"))
end

"""
    outbreak_supply_by_location(forcing, forcing_idx, calendar_year, production)::Vector{Float64}

Larvae arriving at each location from outbreaks outside the domain in `calendar_year`:
`production` times the reef's outbreak-boundary coefficient for that year, under annual
matrix `forcing_idx` (0 = the mean over the annual matrices). Zero in years the boundary
does not cover.
"""
function outbreak_supply_by_location(
    forcing::CotsReefForcing, forcing_idx::Int, calendar_year::Int, production::Float64
)::Vector{Float64}
    year_idx = findfirst(==(calendar_year), forcing.outbreak_years)
    isnothing(year_idx) && return zeros(Float64, length(forcing.site_to_reef))
    coefficients = if forcing_idx == 0
        annual = @view(forcing.outbreak_supply[:, year_idx, :])
        vec(sum(annual; dims=2) ./ size(annual, 2))
    else
        forcing.outbreak_supply[:, year_idx, forcing_idx]
    end
    return [production * coefficients[reef] for reef in forcing.site_to_reef]
end
