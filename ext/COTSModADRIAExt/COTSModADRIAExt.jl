"""
ADRIA adapter for COTSMod: the `COTSMod.adria_model()` submodel for ADRIA.jl, loaded when
`ADRIA` (with `ADRIAinterfaces`, `CSV` and `DataFrames`) is loaded alongside COTSMod.
"""
module COTSModADRIAExt

using DataFrames: DataFrame
using CSV
using SparseArrays: SparseMatrixCSC, sparse
using Statistics: mean
using Random: AbstractRNG, MersenneTwister
using TOML

using ADRIA: location_connectivity
using ADRIAinterfaces
using ADRIAinterfaces: ParamSpec

import COTSMod

include("cots_factors.jl")
include("cots_inputs.jl")
include("cots_dynamics.jl")

"""
    COTSMod.adria_model()::CotsSubmodel

The COTS submodel for `ADRIA.attach!(domain, COTSMod.adria_model())`.
"""
COTSMod.adria_model()::CotsSubmodel = CotsSubmodel()

end
